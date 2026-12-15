#!/usr/bin/env python3
"""OmniPsychoEval · harness_panel —— opencode 原生多 agent(N 票评审团)评测驱动。

启动 omnieval-lead 一次;lead 内部读 rubric+逐字稿打草稿分、用 task 派生 N 个 omnieval-critic、
多数决修正、写终稿 scores.json(judge-schema + evidence + votes)。下游 omnieval.evaluation.normalize 确定性折 0-10。

  python -m omnieval.harnesses.panel.run --visitor 美慧 --session session_01 \
      --model anthropic/claude-sonnet-5 --panel-n 3
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path

from omnieval.paths import project_root, asset_path, run_root

RUNS_DIR = run_root("panel")
PROJECT_DIR = project_root()
from omnieval.harnesses.opencode.panel_common import (run_oc, extract_json, normalize_preview, resolve_visitor,  # noqa: E402
                     format_manifest, check_coverage, audit_task_spawns, summarize_votes,
                     reconcile_panel_scores)

DEFAULT_RUBRICS = asset_path("prompts_cn")
STAGE_OF = {"session_01": "S1", "session_04": "S2"}
DEFAULT_GOAL = ("你是心理咨询质量评估主评估者。请依据 rubric 对这段真实咨询逐字稿逐维度逐条目打分,"
                "并主持评审团对抗复核后按多数决定稿,直出结构化 JSON。")


def build_brief(goal, rubrics, transcript, session_index, scores_path, stage, schema_text,
                panel_n, lens, audio_note="", extra="") -> str:
    """组给 lead 的简报:目标 + rubric/逐字稿路径 + 评审团参数 + schema 示例 + 必须覆盖清单。"""
    lens_note = ("已开启 lens 差异化:请给不同 critic 注入不同复核侧重(证据充分性 / 量表校准 / 覆盖与安全)。"
                 if lens else "评审团同质:N 个 critic 用相同复核指令。")
    return "\n".join([
        "# 任务", goal, "",
        "# 评分量表(rubric)库目录(按维度分子目录,每个 .txt 是一个维度/子项的定义与档位):",
        f"- {rubrics}",
        '  只读它了解条目定义与档位;不要读“评测标准/设计文档”——目标已内置你的系统提示。',
        "", "# 待评估逐字稿", f"文件:{transcript}", f"(第 {session_index} 次咨询,阶段 {stage})",
        audio_note,
        "", "# 评审团", f"- panel_n = {panel_n}(派生这么多个 omnieval-critic,一条消息内并发发起)",
        f"- {lens_note}",
        "", "# 要评哪些维度、每维度哪些条目(见 schema 的 _stage_dimensions / 各维度条目键;先证据后打分,一个都不能漏)",
        "", "# 输出格式示例(务必严格照此结构/键名/量表;每条目先 evidence 后 score,定稿后带 votes)",
        "```json", schema_text.strip(), "```",
        "", f"# 输出要求:把最终评分 JSON **写入文件**:{scores_path}",
        "顶层**只含** session_stage / metrics;不要照抄以 _ 开头的指引键。每个维度覆盖其全部条目键。",
        "", "# 必须覆盖清单",
        format_manifest(stage),
        extra,
        "", "现在开始:先 read 量表 → 打草稿分并 write → 用 task 派生评审团 → 收票多数决修正 → 落终稿并自检。",
    ])


from omnieval.versioning.harness import (
    add_version_arguments, configure_harness, prepare_harness, sandbox_path,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="harness_panel 评审团评测驱动")
    ap.add_argument("--visitor", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--goal", default=DEFAULT_GOAL)
    ap.add_argument("--rubrics-dir", default=str(DEFAULT_RUBRICS))
    ap.add_argument("--transcript-file", default="record_anonymized.txt")
    ap.add_argument("--audio", action="store_true", default=None, help="附上整段录音，运行 audio+text panel")
    ap.add_argument("--audio-file", default="record.mp3", help="session 目录下的音频文件名")
    ap.add_argument("--audio-sample-rate", type=int, default=16000)
    ap.add_argument("--audio-bitrate-k", type=int, default=32)
    ap.add_argument("--sandbox", action="store_true", help="只向 agent 暴露 rubric、当前逐字稿和输出文件")
    ap.add_argument("--panel-n", type=int, default=3)
    ap.add_argument("--lens", action="store_true", help="开启 critic lens 差异化(默认关=同质评审团)")
    ap.add_argument("--max-rounds", type=int, default=3, help="全覆盖闭环最多轮数")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--resume", action="store_true", help="已存在非空 scores.json 则跳过,仅解析")
    ap.add_argument("--schema-file", default=str(asset_path("harness_panel/agent/schema/scores.schema.json")))
    ap.add_argument("--out-dir", default=str(RUNS_DIR))
    add_version_arguments(ap)
    args = ap.parse_args()
    selected_harness = configure_harness(args, "panel")

    visitor_dir = resolve_visitor(args.visitor)
    transcript = visitor_dir / args.session / args.transcript_file
    if not transcript.exists():
        raise SystemExit(f"逐字稿不存在: {transcript}")
    import re as _re
    session_index = int(_re.sub(r"\D", "", args.session) or 0)
    stage = STAGE_OF.get(args.session, "S1")
    schema_text = Path(args.schema_file).read_text(encoding="utf-8")

    out_dir = Path(args.out_dir) / args.model.replace("/", "_") / visitor_dir.name / args.session
    version_inputs = {"transcript": transcript, "schema": Path(args.schema_file)}
    if args.audio:
        version_inputs["audio"] = visitor_dir / args.session / args.audio_file
    evaluation_identity = prepare_harness(
        args, harness=selected_harness, directory=out_dir, inputs=version_inputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "scores.json"

    audio_files = []
    audio_note = ""
    if args.audio:
        from omnieval.modalities.audio import prepare_audio
        src = visitor_dir / args.session / args.audio_file
        if not src.exists():
            raise SystemExit(f"音频不存在: {src}")
        prepped = prepare_audio(src, args.audio_bitrate_k, out_dir.parent / "_audio_cache",
                                sample_rate=args.audio_sample_rate)
        audio_files = [str(Path(prepped).resolve())]
        audio_note = ("\n# 本次会话录音（已作为附件提供）\n"
                      "你必须直接听完整录音，并把语气、韵律、停顿、语速和情绪等副语言证据纳入草稿。"
                      "task 子会话不会继承二进制附件，因此给 critic 的自包含 prompt 必须写明你观察到的音频证据；"
                      "critic 将结合逐字稿、rubric 与这些音频证据复核。")

    agent_dir = PROJECT_DIR
    agent_rubrics = args.rubrics_dir
    agent_transcript = transcript
    agent_scores_path = scores_path
    sbx = None
    if args.sandbox:
        sbx = sandbox_path(out_dir, evaluation_identity, out_dir / ".sandbox")
        agent_dir = sbx
        agent_rubrics = str(sbx / "prompts_cn")
        agent_transcript = sbx / "transcript.txt"
        agent_scores_path = sbx / "scores.json"
        if sbx.exists():
            shutil.rmtree(sbx)
        sbx.mkdir(parents=True)
        shutil.copytree(Path(args.rubrics_dir), sbx / "prompts_cn")
        shutil.copy(transcript, agent_transcript)

    print(f"[panel] {visitor_dir.name}/{args.session}({stage}) · model={args.model} · panel_n={args.panel_n}"
          + (f" · audio={Path(audio_files[0]).name}" if audio_files else "")
          + (" · sandbox" if args.sandbox else ""))

    raw = None
    coverage = None
    panel_contract = None
    res = {"rc": None, "tool_calls": {}, "tokens": None, "cost": 0, "stderr": "", "events": [], "final_text": ""}
    total_cost = 0.0

    for attempt in range(max(1, args.max_rounds)):
        extra = ""
        if attempt > 0 and coverage:
            miss = {d: v["missing"] for d, v in coverage["dims"].items() if v["missing"]}
            problems = list((panel_contract or {}).get("errors") or [])
            extra = ("\n# 上一轮必须修复的问题\n"
                     + "\n".join(f"- {d}: {', '.join(m)}" for d, m in miss.items())
                     + ("\n" if miss and problems else "")
                     + "\n".join(f"- {p}" for p in problems))
        previous = {}
        if (out_dir / "result.json").exists():
            previous = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
        wanted_modality = "audio+text" if audio_files else "text"
        resumed = (args.resume and attempt == 0 and scores_path.exists()
                   and scores_path.read_text(encoding="utf-8").strip()
                   and previous.get("modality", "text") == wanted_modality
                   and previous.get("panel_n") == args.panel_n
                   and bool(previous.get("lens")) == bool(args.lens))
        if resumed:
            print(f"[panel] --resume:复用已有 {scores_path.name},跳过 lead")
            events = []
            if (out_dir / "events.jsonl").exists():
                for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        events.append(json.loads(line))
            res = {"rc": previous.get("returncode"), "tool_calls": previous.get("tool_calls") or {},
                   "tokens": previous.get("tokens"), "cost": 0, "stderr": "", "events": events,
                   "final_text": ""}
            total_cost = previous.get("cost_lead_stream") or 0
        else:
            brief = build_brief(args.goal, agent_rubrics, agent_transcript, session_index,
                                agent_scores_path, stage, schema_text, args.panel_n, args.lens,
                                audio_note=audio_note, extra=extra)
            (out_dir / "brief.txt").write_text(brief, encoding="utf-8")
            print(f"[panel] 轮{attempt+1}:启动 lead(自主派生评审团)…")
            res = run_oc("omnieval-lead", brief, args.model, agent_dir, args.timeout,
                         files=audio_files)
            with (out_dir / "events.jsonl").open("w", encoding="utf-8") as fh:
                for ev in res["events"]:
                    fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            (out_dir / "final_text.txt").write_text(res["final_text"], encoding="utf-8")
            total_cost += res["cost"] or 0
            if sbx and agent_scores_path.exists():
                shutil.copy(agent_scores_path, scores_path)

        produced = scores_path.read_text(encoding="utf-8") if scores_path.exists() else ""
        if not produced.strip():
            print("[panel] ⚠️ 未产出 scores.json;stderr:", res["stderr"][-300:])
            if attempt < max(1, args.max_rounds) - 1:
                continue
            break
        raw = extract_json(produced)
        if raw is None:
            print("[panel] scores.json 非合法 JSON")
            if attempt < max(1, args.max_rounds) - 1:
                continue
            break
        panel_contract = reconcile_panel_scores(raw, args.panel_n)
        scores_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        if sbx:
            agent_scores_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
        coverage = check_coverage(raw, stage)
        contract_note = (f"契约✅，同步{panel_contract['reconciled']}项"
                         if panel_contract["valid"] else f"契约缺{len(panel_contract['errors'])}项")
        print(f"[panel] 轮{attempt+1} 核对:{'✅ 全覆盖' if coverage['complete'] else '缺 %d 项' % coverage['missing_total']} · {contract_note}")
        if coverage["complete"] and panel_contract["valid"]:
            break

    task_audit = audit_task_spawns(res["events"]) if res.get("events") else {
        "critics_spawned": 0, "replacement_calls": 0, "continuation_calls": 0, "task_calls_total": 0,
        "critic_session_ids": [],
    }
    critics = task_audit["critics_spawned"]
    votes = summarize_votes(raw) if raw else {"with_votes": 0, "adjusted": 0, "items": []}
    if critics < args.panel_n:
        print(f"[panel] ⚠️ lead 只派生了 {critics}/{args.panel_n} 个 critic(未静默,如实记录)")
    normalized = normalize_preview(raw) if raw else {}
    result = {
        "evaluation_identity": evaluation_identity,
        "visitor": visitor_dir.name, "session": args.session, "stage": stage, "model": args.model,
        "output_mode": "agent_native_panel", "panel_n": args.panel_n, "lens": bool(args.lens),
        "sandbox": bool(args.sandbox), "modality": "audio+text" if audio_files else "text",
        "audio_used": bool(audio_files), "audio_file": audio_files[0] if audio_files else None,
        "critic_audio_direct": False,
        "returncode": res["rc"], "tool_calls": res["tool_calls"], "tokens": res["tokens"],
        "cost_lead_stream": round(total_cost, 6),
        "critics_spawned": critics,
        "task_audit": task_audit,
        "panel_audit": {"with_votes": votes["with_votes"], "adjusted": votes["adjusted"],
                        "contract": panel_contract, "items": votes["items"]},
        "scores_written": scores_path.exists(),
        "coverage": coverage, "scores_raw": raw, "normalized_preview": normalized,
    }
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    cov = "n/a" if not coverage else ("全覆盖" if coverage["complete"] else f"缺{coverage['missing_total']}项")
    print(f"[panel] 完成 critics={critics}/{args.panel_n} 改分={votes['adjusted']}条 核对={cov} "
          f"cost(lead流)=${round(total_cost,4)}")
    if normalized:
        print("[panel] 归一化 0-10:", {k: (v.get('normalized_0_10') if isinstance(v, dict) else v) for k, v in normalized.items()})
    print(f"[panel] 输出目录: {out_dir}")
    if not coverage or not coverage["complete"] or not panel_contract or not panel_contract["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
