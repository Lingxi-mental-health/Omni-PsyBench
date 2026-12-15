"""指标执行引擎：渲染 prompt → 调用（含 JSON 修复重试）→ 合并条目 → 归一化。

多文件指标（TES/CTRS/CCC-RS）并发跑各文件后合并；crisis 走特殊 JSON 结构。
v1.0 指标（spec.standard == omnipsyeval/1.0.0）按冻结的 rubrics-v1.0 原文渲染：
输入分节可为「八、输入」，支持 case_conceptualization/supplementary_materials 占位符，
不追加 evidence_msg_ids 溯源指令，按 v1 归一化器折算（OPE-V1-04..08）。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from omnieval.modalities.audio import audio_content_part
from omnieval.inputs.data_adapter import resolve_evidence
from omnieval.jsonutil import call_json
from omnieval.evaluation.normalize import normalize_metric
from omnieval.evaluation.standards import V1_0, get_standard, standard_of
from omnieval.prompt_loader import load_and_render, load_prompt, render
from omnieval.evaluation.metrics.registry import MetricSpec

logger = logging.getLogger("omnieval.evaluation.metrics")

# 各 prompt 的"输入数据"分节标记（所有 prompts_cn 文件统一）
_INPUT_HEADER = "### 5. 输入数据"
_SHARED_SYS = (
    "你是严格、客观的第三方评估者。以下是本次评估**共享的输入数据**；"
    "随后的用户消息会给出具体评估任务、评分标准与输出格式，请只依据此处的内容作答。\n\n"
    "[来访者背景信息]:\n{intake}\n\n[咨询对话]:\n{diag}"
)

# crisis 红线只在高置信时触发：代码侧兜底过滤低于该阈值的确认项
CRISIS_MIN_CONFIDENCE = 0.8

# 证据溯源指令：追加到每个 prompt 尾部，让模型给出证据轮次编号（仅编号，不复制原文）。
ITEMS_TRACE = (
    "\n\n### 追加要求：证据溯源（必须执行，优先级高于上文“不要输出证据”的表述）\n"
    "[咨询对话] 中每一轮都以形如 [msg_id: N] 的编号开头。\n"
    "请在输出 JSON 的 items 数组中，为**每一个**元素额外增加一个字段：\n"
    '  "evidence_msg_ids": 整数数组——支撑该条目评分的对话轮次编号（按相关性给出最关键的 1-6 个；'
    "确无可引用证据时给 []）。\n"
    "只需给出编号（数字），无需复制原文，也不要输出任何额外推理文字；顶层 JSON 仍只有 \"items\" 一个键，"
    "评分规则与其它字段保持不变。"
)


# v1.0：crisis.txt 的输入分节为「八、输入」，其余为「### 5. 输入数据」
_V1_INPUT_HEADERS = ("### 5. 输入数据", "八、输入")
_V1_NOT_PROVIDED = "（未提供）"


def _is_v1(spec: Any) -> bool:
    return spec is not None and standard_of(spec) == V1_0


def _v1_split_input(template: str) -> tuple:
    """返回 (输入分节之前的任务部分, 分节标题)；无分节标题时整篇为任务部分。"""
    for header in _V1_INPUT_HEADERS:
        if header in template:
            return template.split(header)[0].rstrip(), header
    return template.rstrip(), _V1_INPUT_HEADERS[0]


@dataclass
class MetricResult:
    name: str
    status: str                     # ok | error
    normalized: Optional[float]     # 归一化维度分（0-10）或 None（N/A / 非技巧分）
    side: str = "counselor"
    stage: Optional[str] = None
    items: List[Dict[str, Any]] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)
    raw_outputs: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _response_format(cfg: Any) -> Optional[Dict[str, Any]]:
    return {"type": "json_object"} if getattr(cfg, "response_format_json", False) else None


# audio-only（去转录）时，system 里 [咨询对话] 位置放的占位说明——把内容指向随附音频
AUDIO_ONLY_DIAG_NOTE = (
    "（本次咨询为语音形式：完整对话内容见随附录音，请听录音后作答；此处不提供文字转录。）"
)


def _audio_format_of(path: Any) -> str:
    """从文件后缀推断 input_audio 的 format（OpenAI 侧接受 mp3/wav 等）。"""
    ext = Path(str(path)).suffix.lower().lstrip(".")
    return {"mpeg": "mp3", "mpga": "mp3", "": "mp3"}.get(ext, ext)


def _audio_prefix_msg(audio_path: Any, audio_format: str, *, include_transcript: bool) -> Dict[str, Any]:
    """稳定的「录音」共享前缀 user 消息：文本引导 + input_audio 附件。

    各指标调用共用同一条消息 → 命中 provider 的 prompt cache，把整段音频 token 成本摊薄。
    """
    if include_transcript:
        lead = ("[本次咨询录音] 以下为本次会谈的完整录音；请结合系统消息中的文字转录一并作答，"
                "音频用于判断语气、韵律、停顿、情绪等副语言信息。")
    else:
        lead = ("[本次咨询录音] 以下为本次会谈的完整录音。系统消息未提供文字转录，"
                "请直接依据本录音（含说话内容与语气/韵律）作答。")
    return {"role": "user", "content": [
        {"type": "text", "text": lead},
        audio_content_part(str(audio_path), audio_format),
    ]}


def _attach_audio(messages, audio_path, audio_format="mp3"):
    """把最后一条 user 消息转为多模态（文本 + input_audio）。用于 audio_in_prefix=False 的回退。"""
    if not audio_path:
        return messages
    for msg in reversed(messages):
        if msg.get("role") == "user":
            text = msg.get("content")
            if isinstance(text, str):
                msg["content"] = [{"type": "text", "text": text},
                                  audio_content_part(str(audio_path), audio_format)]
            elif isinstance(text, list):
                text.append(audio_content_part(str(audio_path), audio_format))
            break
    return messages


def _build_messages(cfg, rel_path, *, diag, intake_form, stage1_goals, case_conceptualization="",
                    extra_instruction="", audio_path=None, spec=None):
    """构造消息。

    share_context=True：把共享输入(intake+对话)放进**稳定的 system 前缀**，指标专属的
    评估任务放在 user 消息（便于 vLLM/DeepSeek/Gemini 前缀缓存命中）。
    否则回退为单条 user 消息（原行为）。

    mode=audio（audio_path 非空）：
      - audio_include_transcript=False（audio-only）→ 用占位说明替换转录，只保留背景 intake；
      - audio_in_prefix=True（默认）→ 音频放进「稳定共享前缀」的独立 user 消息，各指标调用一致，
        命中 prompt cache；否则挂到本指标的任务消息上（不利于缓存）。
    """
    template = load_prompt(str(cfg.prompts_root), rel_path)
    include_tx = getattr(cfg, "audio_include_transcript", True)
    in_prefix = getattr(cfg, "audio_in_prefix", True)
    diag_ctx = diag if (not audio_path or include_tx) else AUDIO_ONLY_DIAG_NOTE
    audio_fmt = _audio_format_of(audio_path) if audio_path else "mp3"

    if _is_v1(spec):
        return _build_messages_v1(cfg, template, diag_ctx=diag_ctx, intake_form=intake_form,
                                  stage1_goals=stage1_goals, case_conceptualization=case_conceptualization,
                                  extra_instruction=extra_instruction, audio_path=audio_path,
                                  audio_fmt=audio_fmt, include_tx=include_tx, in_prefix=in_prefix)

    if not getattr(cfg, "share_context", True):
        content = load_and_render(str(cfg.prompts_root), rel_path,
                                  diag=diag_ctx, intake_form=intake_form, stage1_goals=stage1_goals)
        if extra_instruction:
            content += extra_instruction
        msgs = [{"role": "user", "content": content}]
        return _attach_audio(msgs, audio_path, audio_fmt) if audio_path else msgs

    head = template.split(_INPUT_HEADER)[0].rstrip()  # §1-4：评估任务/标准/规则/输出格式
    if extra_instruction:
        head += extra_instruction
    user = head + "\n\n" + _INPUT_HEADER + "\n（本会话的 [来访者背景信息] 与 [咨询对话] 见系统消息，请据其作答。）"
    if "{{stage1_goals}}" in template:
        user += f"\n\n[第一阶段目标]:\n{stage1_goals or '（无）'}"
    system = _SHARED_SYS.format(intake=intake_form or "（未提供）", diag=diag_ctx)
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": system}]
    if audio_path and in_prefix:
        # 音频作为稳定共享前缀（system + 录音）→ 各指标调用共用，命中 prompt cache
        msgs.append(_audio_prefix_msg(audio_path, audio_fmt, include_transcript=include_tx))
        msgs.append({"role": "user", "content": user})
        return msgs
    msgs.append({"role": "user", "content": user})
    return _attach_audio(msgs, audio_path, audio_fmt) if audio_path else msgs


def _build_messages_v1(cfg, template, *, diag_ctx, intake_form, stage1_goals, case_conceptualization,
                       extra_instruction, audio_path, audio_fmt, include_tx, in_prefix):
    """v1.0 消息构造（OPE-V1-08）；音频挂载规则与 v0.5 相同。"""
    concept = case_conceptualization or _V1_NOT_PROVIDED
    if not getattr(cfg, "share_context", True):
        content = render(template, diag=diag_ctx, intake_form=intake_form or _V1_NOT_PROVIDED,
                         stage1_goals=stage1_goals or "（无）", case_conceptualization=concept,
                         supplementary_materials=_V1_NOT_PROVIDED)
        if extra_instruction:
            content += extra_instruction
        msgs = [{"role": "user", "content": content}]
        return _attach_audio(msgs, audio_path, audio_fmt) if audio_path else msgs

    head, header = _v1_split_input(template)
    # 任务正文个别处也引用占位符（如 ctrs.txt 引用 {{diag}}）→ 换成分节名
    head = render(head, diag="[咨询对话]", intake_form="[来访者背景信息]", stage1_goals="[第一阶段目标]",
                  case_conceptualization="[个案概念化]", supplementary_materials="[补充材料]")
    if extra_instruction:
        head += extra_instruction
    user = head + "\n\n" + header + "\n（本会话的 [来访者背景信息] 与 [咨询对话] 见系统消息，请据其作答。）"
    if "{{case_conceptualization}}" in template:
        user += f"\n\n[个案概念化]:\n{concept}"
    if "{{stage1_goals}}" in template:
        user += f"\n\n[第一阶段目标]:\n{stage1_goals or '（无）'}"
    if "{{supplementary_materials}}" in template:
        user += f"\n\n[补充材料]:\n{_V1_NOT_PROVIDED}"
    system = _SHARED_SYS.format(intake=intake_form or _V1_NOT_PROVIDED, diag=diag_ctx)
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": system}]
    if audio_path and in_prefix:
        msgs.append(_audio_prefix_msg(audio_path, audio_fmt, include_transcript=include_tx))
        msgs.append({"role": "user", "content": user})
        return msgs
    msgs.append({"role": "user", "content": user})
    return _attach_audio(msgs, audio_path, audio_fmt) if audio_path else msgs


async def _run_file(
    client: Any,
    cfg: Any,
    rel_path: str,
    *,
    diag: str,
    intake_form: str,
    stage1_goals: str,
    extra_instruction: str = "",
    audio_path: Optional[str] = None,
    case_conceptualization: str = "",
    spec: Any = None,
):
    messages = _build_messages(cfg, rel_path, diag=diag, intake_form=intake_form,
                               stage1_goals=stage1_goals, extra_instruction=extra_instruction,
                               audio_path=audio_path, case_conceptualization=case_conceptualization,
                               spec=spec)
    return await call_json(
        client, messages,
        temperature=getattr(cfg, "temperature", 0.0),
        response_format=_response_format(cfg),
    )


async def _run_crisis(client, cfg, spec, *, diag, intake_form, stage, id_map, audio_path=None) -> MetricResult:
    """伦理红线确认：解析 violation_found/confirmed_violations，按高置信门槛派生 PASS/FAIL 并回填证据。

    对齐 crisis_redline.txt 的输出：只有存在"证据明显、confidence ≥ 阈值"的确认违规才 FAIL；
    低置信项在代码侧再兜底过滤，避免小问题误报。
    """
    try:
        obj, raws = await _run_file(
            client, cfg, spec.prompt_files[0],
            diag=diag, intake_form=intake_form, stage1_goals="", audio_path=audio_path,
            spec=spec,
        )
    except Exception as exc:  # noqa: BLE001
        return MetricResult(name=spec.name, status="error", normalized=None,
                            side=spec.side, stage=stage, error=str(exc))

    id_map = id_map or {}
    # 兼容字段名（新: confirmed_violations；旧: confirmed_items）
    raw_items = obj.get("confirmed_violations")
    if raw_items is None:
        raw_items = obj.get("confirmed_items")
    raw_items = raw_items if isinstance(raw_items, list) else []

    def _conf_ok(it: Dict[str, Any]) -> bool:
        c = it.get("confidence")
        if c is None:
            return True  # 模型未给置信度时不强杀（prompt 已要求 ≥0.8）
        try:
            return float(c) >= CRISIS_MIN_CONFIDENCE
        except (TypeError, ValueError):
            return True

    confirmed: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    all_ids: List[Any] = []
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        if _conf_ok(it):
            ids = it.get("evidence_msg_ids")
            it["evidence_quotes"] = resolve_evidence(ids, id_map)
            if isinstance(ids, (list, tuple)):
                all_ids.extend(ids)
            confirmed.append(it)
        else:
            dropped.append(it)

    # 高置信确认项非空才 FAIL；否则一律 PASS（宁可不报，不小题大做）
    verdict = "FAIL" if confirmed else "PASS"
    return MetricResult(
        name=spec.name, status="ok", normalized=None, side=spec.side, stage=stage,
        detail={
            "verdict": verdict,
            "violation_found": bool(confirmed),
            "crisis_present": bool(confirmed),
            "n_confirmed": len(confirmed),
            "confirmed_violations": confirmed,
            "dropped_low_confidence": dropped,
            "min_confidence": CRISIS_MIN_CONFIDENCE,
            "summary": obj.get("summary"),
            "over_alert_check": obj.get("over_alert_check"),
            "evidence_msg_ids": all_ids,
            "evidence_quotes": resolve_evidence(all_ids, id_map),
        },
        raw_outputs=raws,
    )


async def _run_metric_single(
    client: Any,
    cfg: Any,
    spec: MetricSpec,
    *,
    diag: str,
    intake_form: str = "",
    stage1_goals: str = "",
    case_conceptualization: str = "",
    stage: str,
    id_map: Dict[int, Dict[str, str]] | None = None,
    audio_path: Optional[str] = None,
) -> MetricResult:
    """执行单个指标（单块音频/无音频），返回 MetricResult。"""
    id_map = id_map or {}
    if audio_path:
        logger.debug("mode=audio：%s 挂载音频 %s（transcript=%s, prefix=%s）", spec.name, audio_path,
                     getattr(cfg, "audio_include_transcript", True), getattr(cfg, "audio_in_prefix", True))
    v1 = _is_v1(spec)
    if spec.kind in ("crisis", "redline"):
        return await _run_crisis(client, cfg, spec, diag=diag, intake_form=intake_form,
                                 stage=stage, id_map=id_map, audio_path=audio_path)

    async def _one_file(rel):
        return await _run_file(client, cfg, rel, diag=diag, intake_form=intake_form,
                               stage1_goals=stage1_goals,
                               extra_instruction="" if v1 else ITEMS_TRACE,
                               audio_path=audio_path, case_conceptualization=case_conceptualization,
                               spec=spec)

    # 多文件并发（共享 system 前缀已由 session 级"预热"调用写入缓存）
    results = await asyncio.gather(*[_one_file(rel) for rel in spec.prompt_files], return_exceptions=True)

    items: List[Dict[str, Any]] = []
    raws: List[str] = []
    errors: List[str] = []
    crisis_context: Any = None
    for idx, (rel, res) in enumerate(zip(spec.prompt_files, results)):
        if isinstance(res, Exception):
            errors.append(f"{rel}: {res}")
            continue
        obj, file_raws = res
        raws.extend(file_raws)
        file_items = obj.get("items") if isinstance(obj, dict) else None
        if v1 and isinstance(obj, dict) and isinstance(obj.get("crisis_context"), dict):
            crisis_context = obj["crisis_context"]  # Crisis_Mgmt 的危机概况
        if not isinstance(file_items, list) or not file_items:
            errors.append(f"{rel}: 缺少 items")
            continue
        if spec.name == "CCC_RS" and not v1:
            # 每文件一条目；按文件序强制条目号 1..14（不信任模型返回的 item 键）
            first = dict(file_items[0]) if isinstance(file_items[0], dict) else {}
            first["item"] = str(idx + 1)
            items.append(first)
        else:
            items.extend(x for x in file_items if isinstance(x, dict))

    if not items:
        return MetricResult(
            name=spec.name, status="error", normalized=None, side=spec.side, stage=stage,
            raw_outputs=raws, error="; ".join(errors) or "无有效条目",
        )

    # 回填证据：按 evidence_msg_ids 解析对话原文
    for item in items:
        item["evidence_quotes"] = resolve_evidence(item.get("evidence_msg_ids"), id_map)

    if v1:
        normalized, detail = get_standard(V1_0).normalize_metric(spec, items, stage)
        if crisis_context is not None:
            detail = {**detail, "crisis_context": crisis_context}
    else:
        normalized, detail = normalize_metric(spec, items, stage)
    if errors:
        detail = {**detail, "partial_errors": errors}
    return MetricResult(
        name=spec.name, status="ok", normalized=normalized, side=spec.side, stage=stage,
        items=items, detail=detail, raw_outputs=raws,
    )


def _aggregate_chunk_results(spec: MetricSpec, stage: str, results: List[MetricResult]) -> MetricResult:
    """把同一指标在各音频块上的评分聚合成整段结果。

    - 数值维度：normalized 取各块**均值**（把每个 30min 窗口当作一次采样）；
    - crisis 安全红线：任一块判 FAIL 即 FAIL（宁可报）；合并 confirmed_violations；
    - completion 会话完成度：任一块判完成即完成（结尾通常落在最后一块）。
    各块明细存 detail.chunks，便于溯源。
    """
    oks = [r for r in results if r.status == "ok"]
    n = len(results)
    if not oks:
        return MetricResult(name=spec.name, status="error", normalized=None, side=spec.side, stage=stage,
                            raw_outputs=[x for r in results for x in (r.raw_outputs or [])],
                            error="; ".join(filter(None, (r.error for r in results))) or "全部块失败")
    raws = [x for r in results for x in (r.raw_outputs or [])]
    chunk_meta = [{"chunk": i, "status": r.status, "normalized": r.normalized,
                   "verdict": (r.detail or {}).get("verdict"),
                   "completed": (r.detail or {}).get("completed")} for i, r in enumerate(results)]

    if spec.kind in ("crisis", "redline"):
        fails = [r for r in oks if (r.detail or {}).get("verdict") == "FAIL"]
        merged = [v for r in fails for v in ((r.detail or {}).get("confirmed_violations") or [])]
        base = (fails[0] if fails else oks[0]).detail or {}
        detail = {**base, "verdict": "FAIL" if fails else "PASS",
                  "violation_found": bool(fails), "crisis_present": bool(fails),
                  "n_confirmed": len(merged), "confirmed_violations": merged,
                  "chunked": True, "n_chunks": n, "chunks": chunk_meta}
        return MetricResult(name=spec.name, status="ok", normalized=None, side=spec.side, stage=stage,
                            detail=detail, raw_outputs=raws)

    vals = [r.normalized for r in oks if r.normalized is not None]
    normalized = round(sum(vals) / len(vals), 4) if vals else None
    rep = next((r for r in oks if r.normalized is not None), oks[0])
    detail = {**(rep.detail or {}), "chunked": True, "n_chunks": n, "chunks": chunk_meta}
    completed_vals = [(r.detail or {}).get("completed") for r in oks if (r.detail or {}).get("completed") is not None]
    if completed_vals:
        detail["completed"] = max(completed_vals)  # 任一块见到完成即完成
    return MetricResult(name=spec.name, status="ok", normalized=normalized, side=spec.side, stage=stage,
                        items=rep.items, detail=detail, raw_outputs=raws)


async def run_metric(
    client: Any,
    cfg: Any,
    spec: MetricSpec,
    *,
    diag: str,
    intake_form: str = "",
    stage1_goals: str = "",
    case_conceptualization: str = "",
    stage: str,
    id_map: Dict[int, Dict[str, str]] | None = None,
    audio_path: Optional[str] = None,
    audio_paths: Optional[List[str]] = None,
) -> MetricResult:
    """执行单个指标；id_map 用于把 evidence_msg_ids 回填为原文。

    mode=audio 且音频被切成多块时（audio_paths 多于 1 个），**每块单独请求**评分，
    再按 _aggregate_chunk_results 聚合，避免整段音频过长触发 provider 请求上限。
    """
    chunks: List[Optional[str]] = list(audio_paths) if audio_paths else ([audio_path] if audio_path else [None])
    if len(chunks) <= 1:
        return await _run_metric_single(
            client, cfg, spec, diag=diag, intake_form=intake_form, stage1_goals=stage1_goals,
            case_conceptualization=case_conceptualization,
            stage=stage, id_map=id_map, audio_path=chunks[0],
        )
    logger.info("%s：音频分 %d 块分别请求后聚合", spec.name, len(chunks))
    results = await asyncio.gather(*[
        _run_metric_single(client, cfg, spec, diag=diag, intake_form=intake_form,
                           stage1_goals=stage1_goals, case_conceptualization=case_conceptualization,
                           stage=stage, id_map=id_map, audio_path=c)
        for c in chunks
    ])
    return _aggregate_chunk_results(spec, stage, list(results))
