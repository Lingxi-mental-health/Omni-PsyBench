"""Real orchestrator resumes using offline judges; no service calls."""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.eval.core.schemas import EvalRuntimeConfig
from src.eval.io.input_adapter import _extract_session_dialogue, adapt_eval_case_file
from src.eval.manager.evaluation_orchestrator import EvaluationOrchestrator


class OfflineClient:
    def __init__(self, **kwargs):
        self.model = kwargs["model"]

    async def aclose(self):
        pass


class OfflineMethod:
    calls = 0

    def get_name(self):
        return "OfflineMethod"

    async def evaluate(self, client, dialogue, profile):
        type(self).calls += 1
        return {"client": 0.0}


class EvaluationContractTests(unittest.TestCase):
    def test_resume_restores_zero_scores_and_invalidates_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "src.eval.manager.evaluation_orchestrator.GPT5ChatClient", OfflineClient
        ):
            root = Path(tmp)
            source = root / "case.json"
            case = {"theoretical": "cbt", "client_info": {"client_id": "synthetic"},
                    "sessions": [{"session_number": 1, "session_dialogue": [
                        {"role": "Client", "text": "I feel tired."},
                        {"role": "Counselor", "text": "Tell me more."}]}]}
            source.write_text(json.dumps(case))
            config = EvalRuntimeConfig(data_root=source, output_root=root / "results",
                method_names=["OfflineMethod"], supported_modalities=["cbt"])
            runner = EvaluationOrchestrator(config)
            runner._instantiate_methods = lambda names: [OfflineMethod() for _ in names]
            OfflineMethod.calls = 0
            first = asyncio.run(runner.run())
            second = asyncio.run(runner.run())
            self.assertEqual(OfflineMethod.calls, 1)
            self.assertEqual(first.results[0]["evaluation_results"], second.results[0]["evaluation_results"])
            self.assertEqual(second.results[0]["evaluation_results"]["client"]["OfflineMethod"], 0.0)
            case["sessions"][0]["session_dialogue"][0]["text"] = "Changed input"
            source.write_text(json.dumps(case))
            asyncio.run(runner.run())
            self.assertEqual(OfflineMethod.calls, 2)
            runner._client.model = "changed-effective-model"
            asyncio.run(runner.run())
            self.assertEqual(OfflineMethod.calls, 3)
            runner._source_fingerprint = "changed-prompt-version"
            asyncio.run(runner.run())
            self.assertEqual(OfflineMethod.calls, 4)
            method = next((root / "results").rglob("OfflineMethod.json"))
            record = json.loads(method.read_text())
            record["scores"] = {}
            method.write_text(json.dumps(record))
            asyncio.run(runner.run())
            self.assertEqual(OfflineMethod.calls, 5)

    def test_sample_patient_role_and_plan_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "session_1.json"
            path.write_text(json.dumps({"modality": "cbt", "profile_snapshot": {"id": "p"},
                "global_plan": {"goal": "fixture"},
                "transcript": [{"role": "patient", "content": "hello"}]}))
            case = adapt_eval_case_file(path).payload
            self.assertEqual(case["sessions"][0]["session_dialogue"][0]["role"], "Client")
            self.assertEqual(case["global_plan"], {"goal": "fixture"})
        with self.assertRaises(ValueError):
            _extract_session_dialogue([{"role": "unknown", "content": "must not disappear"}])


if __name__ == "__main__":
    unittest.main()
