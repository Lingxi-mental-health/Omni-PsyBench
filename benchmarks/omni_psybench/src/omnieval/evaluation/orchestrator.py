"""异步评测编排：发现 → 角色归一化 → intake → 判阶段 → 逐 session 跑指标 → 聚合报告。

支持 resume（按已存在结果文件跳过）与分层 JSON 输出。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from omnieval.results import manifest as manifest_io
from omnieval.versioning.pipeline import prepare_pipeline, validate_config
from omnieval.prompt_loader import load_prompt
from omnieval.results.aggregate import build_report, stage_score
from omnieval.modalities.client import ChatClient
from omnieval.modalities.audio import prepare_audio_chunks
from omnieval.config import EvalConfig
from omnieval.inputs.data_adapter import (
    Session,
    build_diag_with_ids,
    discover_visitors,
    resolve_roles,
    select_visitors,
)
from omnieval.inputs.goals import GoalUpdate, render_goals
from omnieval.inputs.intake import generate_intake, generate_stage1_goals
from omnieval.evaluation.metrics.base import MetricResult, run_metric
from omnieval.evaluation.standards import V0_5, ScoringStandard, get_standard
from omnieval.evaluation.stage_router import classify_stage

logger = logging.getLogger("omnieval")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _sanitize_model(model: str) -> str:
    """把模型名清洗为可用作目录名的片段（去掉 / @ : 等）。"""
    return re.sub(r"[^0-9A-Za-z._-]+", "-", model or "model").strip("-") or "model"


def run_dir_name(model: str, when: datetime, run_id: str = "") -> str:
    """运行目录名：eval_{model}_{DATE}_{TIME}[_{run_id[:8]}]（短 UUID 消除同秒撞名）。"""
    base = f"eval_{_sanitize_model(model)}_{when:%Y%m%d_%H%M%S}"
    return f"{base}_{run_id[:8]}" if run_id else base


def _load_metric_result(path: Path) -> MetricResult:
    d = json.loads(path.read_text(encoding="utf-8"))
    return MetricResult(
        name=d["name"], status=d.get("status", "ok"), normalized=d.get("normalized"),
        side=d.get("side", "counselor"), stage=d.get("stage"), items=d.get("items", []),
        detail=d.get("detail", {}), raw_outputs=d.get("raw_outputs", []), error=d.get("error"),
    )


class Orchestrator:
    def __init__(self, cfg: EvalConfig) -> None:
        self.cfg = cfg
        self.client: Optional[ChatClient] = None       # 评分（可带音频）
        self.aux_client: Optional[ChatClient] = None    # 脚手架/预处理（纯文本）
        self.run_root: Path = Path(cfg.output_root)
        self.run_id: str = ""
        self.task_id: str = ""
        self.evaluation_identity: Dict[str, Any] = {}
        # 由解析出的 release 决定（run() 开头设置）；默认 v0.5
        self.standard: ScoringStandard = get_standard(None)

    # ---- 缓存文本工件（intake / goals），支持 resume ----
    async def _cached_text(self, path: Path, producer) -> str:
        if self.cfg.resume and not self.cfg.overwrite and path.exists():
            return path.read_text(encoding="utf-8")
        text = await producer()
        _write_json_text(path, text)
        return text

    async def _resolve_stages(
        self, visitor_out: Path, sessions: List[Session], diags: Dict[int, Any]
    ) -> Dict[int, tuple]:
        """判定各 session 阶段，带缓存 _stages.json。

        resume 时优先用缓存；缓存缺项则从已有 session_NN.json 回种（增量追加时省判阶段调用），
        仍缺才调 classify_stage。overwrite 则全部重判。
        """
        stages_path = visitor_out / "_stages.json"
        cache: Dict[str, Dict[str, str]] = {}
        use_cache = self.cfg.resume and not self.cfg.overwrite
        if use_cache and stages_path.exists():
            try:
                cache = json.loads(stages_path.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                cache = {}
        if use_cache:  # 从已有 session_NN.json 回种阶段
            for s in sessions:
                if str(s.session_index) in cache:
                    continue
                sp = visitor_out / f"{s.session_name}.json"
                if sp.exists():
                    try:
                        d = json.loads(sp.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    if d.get("stage"):
                        cache[str(s.session_index)] = {
                            "stage": d["stage"],
                            "reason": d.get("stage_reason") or "（回种自 session 结果）",
                        }

        async def _stage(sess: Session):
            key = str(sess.session_index)
            if key in cache and cache[key].get("stage"):
                return sess.session_index, cache[key]["stage"], cache[key].get("reason", "")
            stg, reason = await classify_stage(
                self.aux_client, str(self.cfg.prompts_root), diags[sess.session_index][0],
                sess.session_index, len(sessions), prompt_file=self.standard.stage_prompt,
            )
            return sess.session_index, stg, reason

        stage_info = {idx: (stg, reason)
                      for idx, stg, reason in await asyncio.gather(*[_stage(s) for s in sessions])}
        _write_json(stages_path, {str(idx): {"stage": stg, "reason": reason}
                                  for idx, (stg, reason) in stage_info.items()})
        return stage_info

    def _load_session_summaries(self, visitor_out: Path, sessions: List[Session]) -> List[Dict[str, Any]]:
        """读盘聚合所需的所有 session_NN.json（本轮新写 + 前序既有），按 session 序返回。"""
        out: List[Dict[str, Any]] = []
        for s in sessions:
            sp = visitor_out / f"{s.session_name}.json"
            if sp.exists():
                try:
                    out.append(json.loads(sp.read_text(encoding="utf-8")))
                except Exception:  # noqa: BLE001
                    logger.warning("无法解析已有 session 结果 %s", sp)
        out.sort(key=lambda d: d.get("session_index", 0))
        return out

    async def _process_session(
        self,
        session: Session,
        diag: str,
        id_map: Dict[int, Dict[str, str]],
        stage: str,
        stage_reason: str,
        role_method: str,
        intake_form: str,
        stage1_goals: str,
        visitor_out: Path,
        *,
        is_transition: bool = False,
        transition_diag: Optional[str] = None,
        transition_id_map: Optional[Dict[int, Dict[str, str]]] = None,
        conceptualization: Optional[str] = None,
    ) -> Dict[str, Any]:
        metrics_dir = visitor_out / session.session_name
        # 保存带 msg_id 编号的对话，便于人工按编号溯源
        _write_json_text(metrics_dir / "_diag_numbered.txt", diag)
        if is_transition and transition_diag:
            _write_json_text(metrics_dir / "_diag_transition.txt", transition_diag)
        METRICS = self.standard.metrics
        names = self.standard.metrics_for_session(stage, is_transition, self.cfg.metrics)
        sem = asyncio.Semaphore(max(1, self.cfg.metric_concurrency))
        # mode=audio：按 cfg 转码(默认 16kHz/32kbps mono) + 可选分块(默认不分块，整段一次)；见 config 音频段
        audio_paths: List[str] = []
        if self.cfg.mode == "audio" and session.audio_path:
            audio_paths = [str(p) for p in prepare_audio_chunks(
                session.audio_path, self.cfg.audio_bitrate_k, self.cfg.audio_chunk_minutes,
                self.run_root / "_audio_cache", sample_rate=self.cfg.audio_sample_rate,
            )]

        computed_names: List[str] = []  # 本次真正（重）算的指标；resume 命中缓存的不计入

        def _inputs_for(spec) -> tuple:
            """按指标选择输入 diag / id_map（过渡指标看前序 S1；CCC-RS 优先用概念化文档）。"""
            if spec.name == "CCC_RS" and spec.uses_conceptualization_doc and conceptualization:
                return conceptualization, {}  # 文档无对话 msg_id
            # CTRS(0807 专家版):S2 评分时附上前期产出的个案概念化文档 + 本次对话
            # (application/strategy 的"与概念化一致性"锚点需要该文档;msg_id 溯源仍指向对话)
            if spec.name == "CTRS" and spec.uses_conceptualization_doc and conceptualization:
                combined = (f"[个案概念化文档](前期评估阶段产出,供评分参照)\n{conceptualization}"
                            f"\n\n[咨询对话]\n{diag}")
                return combined, id_map
            if spec.transition_only and transition_diag is not None:
                return transition_diag, (transition_id_map or {})
            return diag, id_map

        async def _one(name: str) -> MetricResult:
            spec = METRICS[name]
            out_path = metrics_dir / f"{name}.json"
            goal_hash = hashlib.sha256(stage1_goals.encode()).hexdigest() if spec.needs_stage1_goals else None
            if self.cfg.resume and not self.cfg.overwrite and out_path.exists():
                try:
                    cached = _load_metric_result(out_path)
                    if not goal_hash or self.cfg.legacy_resume or cached.detail.get("goals_sha256") == goal_hash:
                        return cached
                except Exception:
                    pass
            m_diag, m_idmap = _inputs_for(spec)
            async with sem:
                try:
                    result = await run_metric(
                        self.client, self.cfg, spec,
                        diag=m_diag, intake_form=intake_form,
                        stage1_goals=stage1_goals if spec.needs_stage1_goals else "",
                        stage=stage, id_map=m_idmap, audio_paths=audio_paths,
                        **({"case_conceptualization": conceptualization or ""}
                           if self.standard.id != V0_5 and spec.uses_conceptualization_doc
                           else {}),
                    )
                except Exception as exc:  # noqa: BLE001
                    result = MetricResult(name=name, status="error", normalized=None,
                                          side=spec.side, stage=stage, error=str(exc))
            if goal_hash:
                result.detail["goals_sha256"] = goal_hash
            _write_json(out_path, result.to_dict())
            computed_names.append(name)
            return result

        if self.cfg.share_context:
            # 按上下文分组：常规(共享会话对话) / 过渡(共享合并对话)。每组先用一个单文件指标
            # "预热"共享 system 前缀（顺序完成，写入缓存），再并发其余 → 兼顾缓存命中与高并发。
            async def _run_group(group: List[str]) -> List[MetricResult]:
                if not group:
                    return []
                group = sorted(group, key=lambda n: (len(METRICS[n].prompt_files) > 1, n))
                out = [await _one(group[0])]  # 预热（首个取单文件指标）
                if len(group) > 1:
                    out += await asyncio.gather(*[_one(n) for n in group[1:]])
                return out

            regular = [n for n in names if not METRICS[n].transition_only]
            trans = [n for n in names if METRICS[n].transition_only]
            res_list = (await _run_group(regular)) + (await _run_group(trans))
            results = {r.name: r for r in res_list}
        else:
            results = {r.name: r for r in await asyncio.gather(*[_one(n) for n in names])}

        # 组装 session 摘要
        dimensions: Dict[str, Any] = {}
        client_side: Dict[str, Any] = {}
        completion_block: Dict[str, Any] = {}
        crisis: Optional[Dict[str, Any]] = None
        for name, r in results.items():
            spec = METRICS[name]
            entry = {"normalized": r.normalized, "status": r.status, "detail": r.detail}
            if spec.side == "counselor":
                dimensions[name] = entry
            elif spec.side == "client":
                client_side[name] = entry
            elif spec.side == "completion":
                completion_block[name] = entry
            elif spec.side == "safety":
                crisis = r.detail

        # 溯源标记：本次真算了指标就盖当前 run/task；纯 resume（无重算）则保留原 session 的标记，
        # 使"这条分由哪次任务产出"稳定不被复跑覆盖。
        fresh = bool(computed_names)
        run_id_stamp, task_id_stamp = self.run_id, self.task_id
        sess_path = visitor_out / f"{session.session_name}.json"
        if not fresh and sess_path.exists():
            try:
                prev = json.loads(sess_path.read_text(encoding="utf-8"))
                run_id_stamp = prev.get("run_id") or run_id_stamp
                task_id_stamp = prev.get("task_id") or task_id_stamp
            except Exception:  # noqa: BLE001
                pass

        session_completion_val = (completion_block.get("Session_Completion") or {}).get("detail", {}).get("completed")
        summary = {
            "evaluation_identity": self.evaluation_identity,
            "run_id": run_id_stamp,
            "task_id": task_id_stamp,
            "mode": self.cfg.mode,
            "audio_include_transcript": (self.cfg.audio_include_transcript if self.cfg.mode == "audio" else None),
            "audio_used": bool(audio_paths) if self.cfg.mode == "audio" else None,
            "audio_chunks": (len(audio_paths) if self.cfg.mode == "audio" else None),
            "visitor_key": session.visitor_key,
            "visitor_name": session.visitor_name,
            "session_index": session.session_index,
            "stage": stage,
            "stage_reason": stage_reason,
            "role_method": role_method,
            "is_transition": is_transition,
            "stage_score": (stage_score(stage, results) if self.standard.id == V0_5
                            else stage_score(stage, results, standard_id=self.standard.id)),
            "dimensions": dimensions,
            "client": client_side,
            "completion": completion_block,          # 咨询完成度块：Client_Coop + Session_Completion
            "session_completion": session_completion_val,
            "crisis": crisis,
            "metrics_run": names,
        }
        _write_json(sess_path, summary)
        return summary, fresh

    async def _goal_history(self, visitor_out: Path, stages: dict, diags: dict,
                            selected: set[int]) -> dict[int, str]:
        if not selected or (self.cfg.metrics and "Goal_Attainment" not in self.cfg.metrics):
            return {}
        baseline_path = visitor_out / "stage1_goals.txt"
        if self.cfg.legacy_resume or (self.cfg.mode == "audio" and not self.cfg.audio_include_transcript):
            # Preserve the legacy and audio-only auxiliary visibility contract.
            first_s2 = min((i for i in stages if stages[i][0] == "S2"), default=None)
            s1 = sorted(i for i in stages if stages[i][0] == "S1")
            before = [i for i in s1 if first_s2 is None or i < first_s2]
            idx = (before or s1 or [min(stages)])[-1]
            goals = await self._cached_text(baseline_path, lambda: generate_stage1_goals(self.aux_client, diags[idx][0]))
            return dict.fromkeys(selected, goals)

        active = {}
        snapshots = {}
        last_selected = max(selected)
        initial_s1 = []
        for idx in sorted(stages):
            if stages[idx][0] != "S1":
                break
            initial_s1.append(idx)
        resume = self.cfg.resume and not self.cfg.overwrite
        for idx in sorted(diags):
            if idx > last_selected:
                break
            stage = stages[idx][0]
            turns = [(turn["role"], turn["text"]) for turn in diags[idx][1].values()]
            update = GoalUpdate(idx, stage, active, turns)
            active = await update.score_snapshot(self.aux_client, visitor_out / f"goals_s{idx:02d}.json", resume)
            snapshots[idx] = render_goals(active)
        # A partial rerun within S1 must never truncate a previously completed baseline.
        if not initial_s1 or initial_s1[-1] <= last_selected:
            baseline = snapshots[initial_s1[-1]] if initial_s1 else ""
            _write_json_text(baseline_path, baseline)
        return snapshots

    async def _process_visitor(self, visitor_key: str, sessions: List[Session]) -> tuple:
        # session_limit 只在未显式指定 session_select 时生效（向后兼容）
        if self.cfg.session_limit and not self.cfg.session_select:
            sessions = sessions[: self.cfg.session_limit]
        visitor_out = self.run_root / visitor_key
        visitor_out.mkdir(parents=True, exist_ok=True)
        vname = sessions[0].visitor_name if sessions else visitor_key

        # 本次要"打分"的 session 集合；其余仅作上下文（角色/阶段序列/过渡/聚合）
        avail = {s.session_index for s in sessions}
        score_set = ({i for i in self.cfg.session_select if i in avail}
                     if self.cfg.session_select else set(avail))

        # 1) 角色归一化 → 带 msg_id 编号的 diag + id_map（并发）
        async def _resolve(sess: Session):
            role_map, method = await resolve_roles(sess.turns, self.aux_client, declared_roles=sess.declared_roles)
            diag, id_map = build_diag_with_ids(sess.turns, role_map)
            return sess, diag, id_map, method

        resolved = await asyncio.gather(*[_resolve(s) for s in sessions])
        diags = {s.session_index: (diag, id_map, method) for s, diag, id_map, method in resolved}

        # 2) intake（首个 session）
        first_diag = diags[sessions[0].session_index][0]
        intake_form = await self._cached_text(
            visitor_out / "intake_form.txt",
            lambda: generate_intake(self.aux_client, first_diag),
        )

        # 3) 判阶段（带缓存 _stages.json；增量时从已有 session_NN.json 回种，省判阶段调用）
        stage_info = await self._resolve_stages(visitor_out, sessions, diags)

        # Reconstruct public goal history before dispatching concurrent session scorers.
        goals_by_session = await self._goal_history(visitor_out, stage_info, diags, score_set)

        # 4b) 可选的个案概念化文档（每来访者一个，有则用于 CCC-RS）
        conceptualization = None
        concept_path = Path(self.cfg.data_root) / visitor_key / "conceptualization.txt"
        if concept_path.exists():
            conceptualization = concept_path.read_text(encoding="utf-8", errors="replace")

        # 5) 跑指标：session 并发（受 session_concurrency 限制），指标内 warm-then-concurrent
        #    先识别"新从 S1 进入 S2"的过渡 session 并预计算合并对话（纯计算、无 I/O）。
        ordered = [s.session_index for s in sessions]  # 已按序
        stage_of = {idx: stage_info[idx][0] for idx in ordered}
        params = []
        for pos, sess in enumerate(sessions):
            idx = sess.session_index
            if idx not in score_set:
                continue  # 非本次打分目标：仅作上下文，不跑指标
            diag, id_map, role_method = diags[idx]
            if not diag.strip():
                logger.warning("跳过空对话 %s/%s", visitor_key, sess.session_name)
                continue
            stg, reason = stage_info[idx]
            prev_stage = stage_of.get(ordered[pos - 1]) if pos > 0 else None
            is_transition = (stg == "S2" and prev_stage == "S1")
            transition_diag = transition_idmap = None
            if is_transition:
                run_idx, q = [], pos - 1
                while q >= 0 and stage_of.get(ordered[q]) == "S1":
                    run_idx.insert(0, ordered[q])
                    q -= 1
                transition_diag, transition_idmap = _combined_diag(run_idx + [idx], diags)
            params.append((sess, diag, id_map, stg, reason, role_method, is_transition, transition_diag, transition_idmap))

        sc = self.cfg.session_concurrency
        sess_sem = asyncio.Semaphore(len(params) if sc <= 0 else max(1, sc))

        async def _do_session(p):
            sess, diag, id_map, stg, reason, role_method, is_tr, tr_diag, tr_idmap = p
            async with sess_sem:
                summary, fresh = await self._process_session(
                    sess, diag, id_map, stg, reason, role_method, intake_form,
                    goals_by_session.get(sess.session_index, ""), visitor_out,
                    is_transition=is_tr, transition_diag=tr_diag,
                    transition_id_map=tr_idmap, conceptualization=conceptualization,
                )
            logger.info("%s %s stage=%s%s score=%s%s", visitor_key, sess.session_name, stg,
                        " (transition)" if is_tr else "", summary["stage_score"],
                        "" if fresh else " (resume, 未重算)")
            return sess.session_index, fresh

        # scored = 本次真正（重）算过指标的 session（纯 resume 命中缓存的不计入）
        results = await asyncio.gather(*[_do_session(p) for p in params])
        scored = sorted(idx for idx, fresh in results if fresh)

        # 6) 报告：从盘上所有 session_NN.json 聚合（本轮新写 + 前序既有），实现增量刷新
        summaries = self._load_session_summaries(visitor_out, sessions)
        report = (build_report(visitor_key, vname, summaries) if self.standard.id == V0_5
                  else build_report(visitor_key, vname, summaries, standard_id=self.standard.id))
        report["evaluation_identity"] = self.evaluation_identity
        report["run_id"] = self.run_id
        report["task_id"] = self.task_id
        _write_json(visitor_out / "report.json", report)
        return report, scored

    async def run(self) -> Dict[str, Any]:
        release = validate_config(self.cfg)
        self.standard = get_standard(release["standard"]["id"])
        load_prompt.cache_clear()
        visitors = discover_visitors(
            Path(self.cfg.data_root), self.cfg.transcript_filename, self.cfg.audio_filename
        )
        all_visitors = visitors
        n_found = len(visitors)
        # 来访者选择：显式 select 优先；否则维持 visitor_limit（前 N）
        if self.cfg.visitor_select:
            visitors = select_visitors(visitors, self.cfg.visitor_select)
        keys = list(visitors.keys())
        if not self.cfg.visitor_select and self.cfg.visitor_limit:
            keys = keys[: self.cfg.visitor_limit]
        logger.info("发现来访者 %d 位（本次处理 %d 位）", n_found, len(keys))

        spec = self.cfg.model_spec()
        logger.info("模型后端=%s model=%s base_url=%s", spec.backend, spec.model, spec.base_url)

        model_meta = {"backend": spec.backend, "model": spec.model, "base_url": spec.base_url}
        candidate_run_id = self.cfg.run_id or manifest_io.new_id()

        # 运行目录：run_dir 显式指定则直接用；否则默认 output_root/eval_{model}_{DATE}_{TIME}_{run_id[:8]}
        if self.cfg.run_dir:
            self.run_root = Path(self.cfg.run_dir)
        elif self.cfg.run_subdir:
            name = self.cfg.run_name or run_dir_name(spec.model, datetime.now(), candidate_run_id)
            self.run_root = Path(self.cfg.output_root) / name
        else:
            self.run_root = Path(self.cfg.output_root)
        self.evaluation_identity = prepare_pipeline(self.cfg, self.run_root, all_visitors)
        self.run_root.mkdir(parents=True, exist_ok=True)

        # 任务台账：复用已有目录的 run_id，否则用 candidate；每次调用追加一条 task 记录
        manifest = manifest_io.load_or_init(self.run_root, run_id=candidate_run_id, model=model_meta)
        self.run_id = manifest["run_id"]
        self.task_id = self.cfg.task_id or manifest_io.new_id()
        task_record = manifest_io.start_task(manifest, task_id=self.task_id, inputs={
            "evaluation_identity": self.evaluation_identity,
            "mode": self.cfg.mode,
            "aux_model": self.cfg.aux_model,
            "audio_include_transcript": (self.cfg.audio_include_transcript if self.cfg.mode == "audio" else None),
            "audio_in_prefix": (self.cfg.audio_in_prefix if self.cfg.mode == "audio" else None),
            "visitor_select": self.cfg.visitor_select,
            "session_select": self.cfg.session_select,
            "metrics": self.cfg.metrics,
            "resume": self.cfg.resume,
            "overwrite": self.cfg.overwrite,
            "model": model_meta,
        })
        manifest_io.save(self.run_root, manifest)
        logger.info("运行输出目录: %s（run_id=%s task_id=%s）", self.run_root, self.run_id, self.task_id)

        reports: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        scored: Dict[str, List[int]] = {}
        sem = asyncio.Semaphore(max(1, self.cfg.visitor_concurrency))

        def _make_client(cspec) -> ChatClient:
            return ChatClient(
                cspec,
                max_concurrency=self.cfg.api_concurrency,
                rps=self.cfg.rps,
                timeout=self.cfg.timeout,
                enable_thinking=self.cfg.enable_thinking,
                reasoning_off=self.cfg.reasoning_off,
                stream=self.cfg.api_stream,
            )

        aux_spec = self.cfg.aux_model_spec()
        usage_main: Dict[str, Any] = {}
        usage_aux: Dict[str, Any] = {}
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(_make_client(spec))
            self.client = client
            if aux_spec is not None:
                self.aux_client = await stack.enter_async_context(_make_client(aux_spec))
                logger.info("脚手架/预处理走 aux 模型：backend=%s model=%s", aux_spec.backend, aux_spec.model)
            else:
                self.aux_client = client

            async def _guarded(key: str):
                async with sem:
                    try:
                        return key, await self._process_visitor(key, visitors[key])
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("来访者处理失败 %s", key)
                        errors.append({"visitor_key": key, "error": str(exc)})
                        return None

            for result in await asyncio.gather(*[_guarded(k) for k in keys]):
                if result is not None:
                    key, (report, scored_idx) = result
                    reports.append(report)
                    scored[key] = scored_idx

            usage_main = dict(getattr(client, "total_usage", {}) or {})
            if self.aux_client is not client:
                usage_aux = dict(getattr(self.aux_client, "total_usage", {}) or {})

        usage = {
            "input_tokens": int(usage_main.get("input_tokens", 0))
            + int(usage_aux.get("input_tokens", 0)),
            "output_tokens": int(usage_main.get("output_tokens", 0))
            + int(usage_aux.get("output_tokens", 0)),
            "cost_usd": round(float(usage_main.get("cost_usd", 0.0))
            + float(usage_aux.get("cost_usd", 0.0)), 8),
            "requests": int(usage_main.get("requests", 0))
            + int(usage_aux.get("requests", 0)),
            "source": "provider_reported",
        }
        task_record["usage"] = usage

        manifest_io.finish_task(task_record, completed=len(reports), failed=len(errors), scored=scored)
        manifest_io.save(self.run_root, manifest)

        summary = {
            "evaluation_identity": self.evaluation_identity,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "mode": self.cfg.mode,
            "n_visitors": len(keys),
            "completed": len(reports),
            "failed": len(errors),
            "errors": errors,
            "scored": scored,
            "model": model_meta,
            "usage": usage,
            "total_cost_usd": usage["cost_usd"],
            "run_dir": str(self.run_root),
            "reports": reports,
        }
        _write_json(self.run_root / "evaluation_summary.json", summary)
        return summary


def _write_json_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _combined_diag(idx_list: List[int], diags: Dict[int, Any]) -> tuple:
    """把若干 session 的对话按 session 顺序合并，连续编号 msg_id；返回 (合并文本, 合并 id_map)。

    用于"新从 S1 进入 S2"的过渡评估（Goal 制定 / CCC-RS 回看前序 S1 会话）。
    """
    lines: List[str] = []
    cmap: Dict[int, Dict[str, str]] = {}
    counter = 0
    for idx in idx_list:
        id_map = diags[idx][1] or {}
        lines.append(f"===== 第 {idx} 次会谈 =====")
        for local in sorted(id_map):
            counter += 1
            turn = id_map[local]
            lines.append(f"[msg_id: {counter}] {turn['role']}: {turn['text']}")
            cmap[counter] = {"role": turn["role"], "text": turn["text"]}
    return "\n".join(lines), cmap


async def run_eval(cfg: EvalConfig) -> Dict[str, Any]:
    return await Orchestrator(cfg).run()
