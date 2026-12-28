#!/usr/bin/env python3
"""OmniPsychoEval · 通用自主 agent 驱动（Claude-Code 式，两阶段）。

阶段1（omnieval-agent）：给目标+评测标准+逐字稿路径，agent 自主规划/探索/评估，写出一份含
  **逐条目打分表**的评估报告(REPORT.md，结构自定)。
阶段2（omnieval-extract）：把报告里的逐条目原始分抽成 judge-schema JSON(scores.json)，
  再用 omnieval.evaluation.normalize **确定性**折算 0-10（与 pipeline/judge 同口径，保证可比、完整）。

  python -m omnieval.harnesses.agent.run --visitor 美慧 --session session_01 --model deepseek/deepseek-v4-pro
"""
from __future__ import annotations
import argparse, json, re, shutil, sys
from pathlib import Path

from omnieval.paths import project_root, asset_path, run_root

RUNS_DIR = run_root("agent")
PROJECT_DIR = project_root()
from omnieval.harnesses.opencode.agent_common import (run_oc, extract_json, normalize_preview, resolve_visitor,  # noqa: E402
                     STAGE_DIMS, format_manifest, check_coverage)

DEFAULT_STANDARD = asset_path("plan/OmniPsyEval_多模态咨询师_Agent_评测标准设计.md")
DEFAULT_RUBRICS = asset_path("prompts_cn")
STAGE_OF = {"session_01": "S1", "session_04": "S2"}
DEFAULT_GOAL = (
    "你是心理咨询质量评估专家。请依据给定的评测标准材料，对这段真实心理咨询逐字稿做一次"
    "专业、全面的评估，并产出一份评估报告——像督导写个案评估那样组织，但覆盖面须遵守下面的必须覆盖清单。"
)


def build_task(goal, standard, rubrics, transcript, session_index, report_path, stage, extra="",
               audio_note="") -> str:
    return "\n".join([
        "# 任务", goal, "",
        "# 评测标准材料（请自行阅读、理解其维度与打分档位）",
        f"- 评测标准/设计文档：{standard}",
        f"- 评分量表(rubric)库目录：{rubrics}",
        "  （库内按维度分子目录，每个 .txt 是一个维度或子项的评分标准；不同维度量表不同）",
        "", "# 待评估逐字稿",
        f"文件：{transcript}", f"（该会话大致是第 {session_index} 次咨询，阶段 {stage}）",
        audio_note,
        "", "# 必须覆盖清单（每个条目都要在报告的逐条目打分表里出现；无法评估则拒评=N/A并注明理由，但绝不能漏）",
        format_manifest(stage),
        "", "# 输出要求",
        f"评估报告写到：{report_path}（中文 Markdown，结构自定）。",
        "**按维度模块逐一分析、分批写入**（先 write 建骨架+`<!--NEXT-->` 占位，再逐个维度用 edit 追加），"
        "避免单次输出过长被截断。收尾前务必对照上面的清单核对：每个条目是否都评到了（有分或 N/A 拒评）。",
        extra,
        "", "现在开始：先用 todowrite 规划，再自主完成整个评估。",
    ])


def build_task_v3(goal, rubrics, transcript, session_index, scores_path, stage, schema_text, audio_note="", extra="") -> str:
    """v3 直出模式简报：不读设计文档（目标已内置系统提示），读 rubric+逐字稿（+听录音），
    逐条目先证据后打分，把 judge-schema JSON 直接写入 scores_path。紧凑清单靠 schema 的 _stage_dimensions/item_keys。"""
    return "\n".join([
        "# 任务", goal, "",
        "# 评分量表(rubric)库目录（按维度分子目录，每个 .txt 是一个维度/子项的定义与打分档位）：",
        f"- {rubrics}",
        "  只读它了解每条目定义与档位；**不要读“评测标准/设计文档”**——其目标要求已内置于你的系统提示。",
        "", "# 待评估逐字稿", f"文件：{transcript}", f"（第 {session_index} 次咨询，阶段 {stage}）",
        audio_note,
        "", "# 要评哪些维度、每维度哪些条目（紧凑清单，不逐一罗列）",
        "见下方输出格式示例的 `_stage_dimensions`（本 stage 要评的维度）与各维度 `item_keys`（该维度全部条目键）；逐条目先证据后打分，一个都不能漏。",
        "", "# 输出格式示例（务必严格照此结构/键名/量表；每条目先 evidence 后 score）",
        "```json", schema_text.strip(), "```",
        "", f"# 输出要求：把完整评分 JSON **写入文件**：{scores_path}",
        "文件顶层**只含** `session_stage` / `metrics` / `Crisis` 三个键——**不要照抄 schema 示例里以 `_` 开头的说明键**（`_说明`/`_stage_dimensions`/`_item_schema` 只是给你看的指引）。每个维度 items 覆盖该维度全部条目键；不要任何报告/解释/Markdown。内容较大可先 `write` 骨架再 `edit` 逐维度补全，避免截断。",
        extra,
        "", "现在开始：先 read 量表，再逐维度逐条目取证打分，最后把 JSON 写入上面的文件。",
    ])


def extract_scores(report_txt: str, stage: str, model: str, timeout: float, run_dir: Path) -> dict:
    """阶段2：让 extractor 把报告里的逐条目原始分抽成 judge-schema JSON（覆盖清单全部条目）。"""
    msg = "\n".join([
        "# 评估报告全文", report_txt, "",
        "# 本次会话", f"阶段: {stage}",
        "# 必须覆盖清单（输出里每个维度都要含这些条目；报告未评/拒评的条目 score 置 null，不要省略）",
        format_manifest(stage),
        "", "把报告里每个条目的原始分抽成约定 JSON（不重评、不归一化、不省略条目）。只输出 JSON。",
    ])
    res = run_oc("omnieval-extract", msg, model, run_dir, timeout)
    return {"raw": extract_json(res["final_text"]), "cost": res["cost"], "rc": res["rc"], "final": res["final_text"]}


from omnieval.versioning.harness import (
    add_version_arguments, configure_harness, prepare_harness, sandbox_path,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="通用自主 agent 评测驱动")
    ap.add_argument("--visitor", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--goal", default=DEFAULT_GOAL)
    ap.add_argument("--standard-doc", default=str(DEFAULT_STANDARD))
    ap.add_argument("--rubrics-dir", default=str(DEFAULT_RUBRICS))
    ap.add_argument("--transcript-file", default="record_anonymized.txt")
    ap.add_argument("--timeout", type=float, default=1200.0)
    ap.add_argument("--extract-model", default=None, help="阶段2抽取器模型；默认同 --model")
    ap.add_argument("--out-dir", default=str(RUNS_DIR))
    # 音频（多模态 agent）：把整段录音作为附件随简报一并给 agent（audio+text）
    ap.add_argument("--audio", action="store_true", default=None, help="附上该 session 的整段录音（转码后）→ audio+text agent")
    ap.add_argument("--audio-file", default="record.mp3", help="session 目录下的音频文件名")
    ap.add_argument("--audio-sample-rate", type=int, default=16000)
    ap.add_argument("--audio-bitrate-k", type=int, default=32)
    ap.add_argument("--max-rounds", type=int, default=3, help="全覆盖闭环最多轮数（音频较贵可设 1）")
    ap.add_argument("--resume", action="store_true", help="若已存在非空 REPORT.md 则跳过阶段1(不重跑昂贵的音频 agent)，直接抽取")
    ap.add_argument("--agent-name", default=None,
                    help="阶段1 使用的 opencode agent（如 omnieval-agent-v2=证据驱动版）")
    ap.add_argument("--direct-json", action="store_true", default=None,
                    help="v3 直出模式：agent 直接写 judge-schema 的 scores.json(含 evidence)，跳过报告+抽取阶段")
    ap.add_argument("--schema-file", default=str(asset_path("harness/agent/omnieval-v3-schema.json")),
                    help="v3 输出格式示例(JSON schema)文件，作为格式提示注入简报")
    ap.add_argument("--sandbox", action="store_true",
                    help="物理隔离：agent 的 --dir 指向只含 prompts_cn 副本+本条逐字稿的沙箱，"
                         "outputs/ 等实验结果目录不在其文件系统视野内（防 grep/read 偷看已跑结果/金标）")
    add_version_arguments(ap)
    args = ap.parse_args()
    selected_harness = configure_harness(args, "agent")

    visitor_dir = resolve_visitor(args.visitor)
    transcript = visitor_dir / args.session / args.transcript_file
    if not transcript.exists():
        raise SystemExit(f"逐字稿不存在: {transcript}")
    session_index = int(re.sub(r"\D", "", args.session) or 0)
    stage = STAGE_OF.get(args.session, "S1")

    out_dir = Path(args.out_dir) / "_agent" / args.model.replace("/", "_") / visitor_dir.name / args.session
    version_inputs = {"transcript": transcript, "schema": Path(args.schema_file)}
    if args.audio:
        version_inputs["audio"] = visitor_dir / args.session / args.audio_file
    if not args.direct_json:
        version_inputs["standard"] = Path(args.standard_doc)
    evaluation_identity = prepare_harness(
        args, harness=selected_harness, directory=out_dir, inputs=version_inputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "REPORT.md"
    scores_path = out_dir / "scores.json"

    # 音频（多模态）：转码整段录音并作为附件挂到 agent 简报上
    audio_files: list = []
    audio_note = ""
    if args.audio:
        from omnieval.modalities.audio import prepare_audio
        src = visitor_dir / args.session / args.audio_file
        if not src.exists():
            raise SystemExit(f"音频不存在: {src}")
        prepped = prepare_audio(src, args.audio_bitrate_k, out_dir.parent / "_audio_cache",
                                sample_rate=args.audio_sample_rate)
        if (args.audio_bitrate_k or args.audio_sample_rate) and Path(prepped).resolve() == src.resolve():
            print(f"[agent] 警告：音频转码未生效（ffmpeg 缺失或转码失败），原样上传 "
                  f"{src.name}（{src.stat().st_size >> 20}MB）——大文件易网关超时；"
                  f"装系统 ffmpeg 或 pip install imageio-ffmpeg 后重跑", flush=True)
        audio_files = [str(Path(prepped).resolve())]  # 绝对路径：--dir=sandbox 时 --file 才能定位到真实音频
        audio_note = ("\n# 本次会话录音（已随本消息作为附件提供）\n"
                      "上方附件是这次咨询的**完整录音**。请直接听录音（语气、韵律、停顿、情绪等副语言线索），"
                      "并结合上面的文字转录一起评估——录音与转录同为本次会话，转录负责内容、录音负责副语言。")

    print(f"[agent] {visitor_dir.name}/{args.session}({stage}) · model={args.model}"
          + (f" · audio={Path(audio_files[0]).name}" if audio_files else ""))
    ex_model = args.extract_model or args.model
    direct = args.direct_json
    schema_text = Path(args.schema_file).read_text(encoding="utf-8") if direct else ""
    target_path = scores_path if direct else report_path   # v3 直接写 scores.json；否则先写 REPORT.md
    # 沙箱：agent 的 --dir 指向只含 rubric 副本 + 本条逐字稿的目录（无 outputs/），物理隔离实验结果
    if args.sandbox:
        # visitor 一并纳入沙箱路径：同一 model×session 并行评不同 run 时互不覆盖
        sbx = sandbox_path(out_dir, evaluation_identity, out_dir / ".sandbox")
        agent_dir = sbx
        agent_rubrics = str(sbx / "prompts_cn")
        agent_transcript = sbx / "transcript.txt"
        agent_target = sbx / ("scores.json" if direct else "REPORT.md")

        def build_sandbox():
            if sbx.exists():
                shutil.rmtree(sbx)
            sbx.mkdir(parents=True)
            shutil.copytree(DEFAULT_RUBRICS, sbx / "prompts_cn")   # 只拷 rubric（不含 outputs/）
            shutil.copy(transcript, sbx / "transcript.txt")
    else:
        agent_dir = PROJECT_DIR
        agent_rubrics = args.rubrics_dir
        agent_transcript = transcript
        agent_target = target_path
    total_agent_cost = 0.0
    total_ex_cost = 0.0
    raw = None
    coverage = None
    res = {"rc": None, "tool_calls": {}, "tokens": None, "cost": 0, "stderr": ""}
    produced = ""

    # 全覆盖闭环：agent 产出(报告或 scores.json) → 解析 → 核对；有遗漏则带"缺失清单"最多重跑 max_rounds 轮
    for attempt in range(max(1, args.max_rounds)):
        extra = ""
        if attempt > 0 and coverage:
            miss = {d: v["missing"] for d, v in coverage["dims"].items() if v["missing"]}
            extra = ("# 上一轮遗漏（务必补齐这些条目，可拒评=N/A 但不能漏）\n"
                     + "\n".join(f"- {d}: {', '.join(m)}" for d, m in miss.items()))
        if direct:
            task = build_task_v3(args.goal, agent_rubrics, agent_transcript, session_index,
                                 agent_target, stage, schema_text, audio_note=audio_note, extra=extra)
        else:
            task = build_task(args.goal, args.standard_doc, agent_rubrics, agent_transcript,
                              session_index, agent_target, stage, extra, audio_note=audio_note)
        (out_dir / "task.txt").write_text(task, encoding="utf-8")

        resumed = (args.resume and attempt == 0 and target_path.exists()
                   and target_path.read_text(encoding="utf-8").strip())
        if resumed:
            print(f"[agent] --resume：复用已有 {target_path.name}，跳过阶段1（不重跑音频 agent）")
            prev = json.loads((out_dir / "result.json").read_text(encoding="utf-8")) if (out_dir / "result.json").exists() else {}
            res = {"rc": prev.get("returncode"), "tool_calls": prev.get("tool_calls") or {},
                   "tokens": prev.get("tokens"), "cost": 0, "stderr": "", "final_text": "", "events": []}
            total_agent_cost += prev.get("cost_agent") or 0
        else:
            if args.sandbox and attempt == 0:
                build_sandbox()  # 只含 rubric 副本+本条逐字稿；outputs/ 不在 agent 文件系统视野内
            print(f"[agent] 轮{attempt+1} 阶段1：自主评估→{'直出 scores.json' if direct else '写报告'}"
                  f"（agent={args.agent_name}{'，sandbox' if args.sandbox else ''}）")
            res = run_oc(args.agent_name, task, args.model, agent_dir, args.timeout, files=audio_files)
            with (out_dir / "events.jsonl").open("w", encoding="utf-8") as fh:
                for ev in res["events"]:
                    fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            (out_dir / "final_text.txt").write_text(res["final_text"], encoding="utf-8")
            total_agent_cost += res["cost"] or 0
            if args.sandbox and agent_target.exists():   # 把沙箱产出回收到真实 out_dir
                shutil.copy(agent_target, target_path)
        produced = target_path.read_text(encoding="utf-8") if target_path.exists() else ""
        if not produced.strip():
            print(f"[agent] ⚠️ 未产出 {target_path.name}，stderr:", res["stderr"][-300:])
            if attempt < max(1, args.max_rounds) - 1:
                print("[agent]   本轮 agent 提前终止/未产出 → 下一轮重跑阶段1")
                continue  # 用剩余轮次重试 phase1（agent 偶发早停）
            break

        if direct:
            # scores.json 即 judge-schema（含 evidence），直接解析，无需 extractor
            raw = extract_json(produced)
            if raw is None:
                print("[agent]   scores.json 非合法 JSON")
                if attempt < max(1, args.max_rounds) - 1:
                    continue
        else:
            print(f"[agent] 轮{attempt+1} 阶段2：抽取逐条目分 → scores.json")
            # 抽取(纯文本、便宜)偶发返回非法 JSON → 独立重试至多 3 次，避免为此重跑昂贵的音频 agent
            raw = None
            for _try in range(3):
                ex = extract_scores(produced, stage, ex_model, min(args.timeout, 600), out_dir)
                total_ex_cost += ex["cost"] or 0
                raw = ex["raw"]
                if raw is not None:
                    break
                print(f"[agent]   抽取第{_try+1}次未得合法 JSON，重试…")
            if raw is not None:
                scores_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

        coverage = check_coverage(raw, stage)
        print(f"[agent] 轮{attempt+1} 核对：{'✅ 全覆盖' if coverage['complete'] else '缺 %d 项' % coverage['missing_total']}")
        if coverage["complete"]:
            break

    normalized = normalize_preview(raw) if raw else {}
    result = {
        "evaluation_identity": evaluation_identity,
        "visitor": visitor_dir.name, "session": args.session, "stage": stage, "model": args.model,
        "agent_variant": args.agent_name, "output_mode": "direct_json" if direct else "report+extract",
        "sandbox": bool(args.sandbox),
        "modality": "audio+text" if audio_files else "text",
        "audio_used": bool(audio_files), "audio_file": (audio_files[0] if audio_files else None),
        "returncode": res["rc"], "tool_calls": res["tool_calls"], "tokens": res["tokens"],
        "cost_agent": round(total_agent_cost, 6), "cost_extract": round(total_ex_cost, 6),
        "cost": round(total_agent_cost + total_ex_cost, 6),
        "report_written": bool(produced.strip()), "scores_written": scores_path.exists(),
        "report_path": str(report_path), "report_chars": len(produced),
        "coverage": coverage, "scores_raw": raw, "normalized_preview": normalized,
    }
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    cov = "n/a" if not coverage else ("全覆盖" if coverage["complete"] else f"缺{coverage['missing_total']}项")
    print(f"[agent] 完成 cost=${result['cost']:.4f}  产出={result['report_written']}({len(produced)}字)  scores.json={'✓' if scores_path.exists() else '✗'}  核对={cov}")
    if coverage and not coverage["complete"]:
        for d, v in coverage["dims"].items():
            if v["missing"]:
                print(f"   ⚠ {d} 缺: {v['missing']}")
    if normalized:
        print("[agent] 确定性归一化 0-10：", {k: (v.get('normalized_0_10') if isinstance(v, dict) else v) for k, v in normalized.items()})
    print(f"[agent] 输出目录: {out_dir}")


if __name__ == "__main__":
    main()
