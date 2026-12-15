"""G3 算子落地闸门:独立审计员逐算子判『可见 + 引证据』。审计模型须与改写模型不同家族。"""
from __future__ import annotations

from typing import Optional

from ..contracts import Ledger, Transcript, Verdict
from ..llm import CompleteFn, parse_llm_json

AUDIT_SYSTEM = """你是独立审计员。逐条核对以下降级算子是否在对话文本中真实落地。
只依据文本判断,必须引用原文片段为证,不得脑补。
只输出一个 JSON 对象:
{"items": [{"operator_id": "<id>", "visible": true/false, "evidence": "<引用原文+一句判断>"}]}"""


class G3OperatorLanding:
    name = "G3_operator_landing"

    def __init__(self, complete_fn: CompleteFn, auditor_model: str) -> None:
        self.complete_fn = complete_fn
        self.auditor_model = auditor_model

    async def check(self, t: Transcript, ledger: Ledger,
                    source: Optional[Transcript] = None) -> Verdict:
        ops = ledger.applied_operators or []
        if not ops:
            return Verdict(sample_id=t.sample_id, gate=self.name, passed=True,
                           auditor_model=self.auditor_model,
                           items=[{"note": "无算子(T3 基线或消融轨),跳过审计"}])
        op_lines = "\n".join(
            f"- {op.operator_id}(维度 {op.dim},声明作用于轮次 {op.turn_indices}):"
            f"预期行为见算子说明;台账证据:{op.evidence_span or '(未填)'}"
            for op in ops)
        dialogue = "\n".join(
            f"[{x.i}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
            for x in t.turns)
        user = f"[待核对算子]\n{op_lines}\n\n[对话文本]\n{dialogue}"
        resp = parse_llm_json(await self.complete_fn(AUDIT_SYSTEM, user))
        items = list(resp.get("items", []))
        got = {it.get("operator_id") for it in items}
        for op in ops:
            if op.operator_id not in got:
                items.append({"operator_id": op.operator_id, "visible": False,
                              "evidence": "审计响应缺失该算子,按未落地处理"})
        return Verdict(sample_id=t.sample_id, gate=self.name,
                       passed=all(bool(it.get("visible")) for it in items
                                  if "operator_id" in it),
                       auditor_model=self.auditor_model, items=items)
