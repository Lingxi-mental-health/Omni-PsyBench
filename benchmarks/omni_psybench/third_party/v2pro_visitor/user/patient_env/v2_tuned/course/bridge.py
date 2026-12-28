# -*- coding: utf-8 -*-
"""tiered_bench 侧集成件(方案 A:counselor reflect → 患者侧跨 session 输入)。

三个职能:
1. load_profiles_personas —— 把职场女性画像库(760 个 JSON,字段见
   docs/mental_status_chinese_carreer_women/profiles)转成 patient_env_v2
   PatientEnvV2 期望的 persona dict(name/age/.../main_problem/growth_experiences/
   cognitive_chains/medical_history/difficulty/...)。
2. CoursePatientAdapter —— 在 tiered_bench/synth/runner.py 里替换
   patient_turn 的位置,签名对齐:
       p = await patient_turn(persona, state, history, warm)
   差别:本适配器把"患者"换成 PatientCourse 编排下的 PatientEnvV2,
   utterance 由 env.step 产生,三 delta 已经累计进 env.state(快变量),
   severity/trust 仍由 runner 自己的 CourseState 维护(疗效涌现公式不变)。
3. build_carryover_from_reflect / render_recap —— session 末把 runner 的
   CourseState(reflect 产物:概念化增量、事件、目标)翻译成
   patient_course.Recap,含 review dict(insight/distortion/negativity 增量)
   与 history_recaps / homework。

调用时序(runner.run_session 改造点):
    adapter.begin(state)            # session 开始:开 env
    for k in range(exchanges):
        c = await counselor_turn(...)
        p = await adapter.patient_turn(state, history)   # 等价于原 patient_turn
    recap = adapter.end(state)      # session 末:产 recap + carryover,供下次
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, List, Tuple

from openai import OpenAI

from ..validation import PatientResponseError

from .course import PatientCourse, Recap, clip_session_review

# ---- 1. 画像转换 -----------------------------------------------------------

# patient_env_v2 env.py::_traits_block 只渲染这 8 个键
_TRAIT_KEYS = ("name", "age", "gender", "occupation", "education",
               "family_status", "medical_history", "language_features")


def persona_from_profile(p: dict) -> dict:
    """画像库 persona dict → patient_env_v2 persona dict(同名字段直取)。

    画像库已经带了 main_problem/growth_experiences/cognitive_chains/
    core_beliefs/distortion_types/medical_history/difficulty,正是
    profile_init.init_state_from_profile 和 env._context_prompt 消费的字段。
    """
    return {k: p[k] for k in (*_TRAIT_KEYS, "main_problem", "growth_experiences",
                              "cognitive_chains", "core_beliefs",
                              "distortion_types", "difficulty", "core_demands",
                              "first_talk", "topic", "profile_id")
            if k in p}


def load_profiles_personas(profiles_dir: str | Path) -> dict[str, dict]:
    """读 profiles 目录下所有 profiles_*.json,返回 {profile_id: persona_dict}。"""
    out: dict[str, dict] = {}
    for f in sorted(Path(profiles_dir).glob("profiles_*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for p in data.get("personas", []):
            pid = p.get("profile_id")
            if pid:
                out[pid] = persona_from_profile(p)
    return out


# ---- 2. session 末:counselor reflect 产物 → 患者侧 Recap -------------------

# ponytail: 三个映射系数都是启发式,与 v2 画像初值系数同量级;上限 ±20
# 防单次会谈把基线拉飞。校准路径同 V2_DESIGN §5.3(环外拟合)。
INSIGHT_PER_VERTICAL = 2.0        # 每条纵向概念化(核心信念等)→ +insight
DISTORTION_PER_AUTO = -1.5        # 每条横向自动思维增量 → −distortion
CAP_SLOW = 20.0                   # 单维跨 session carryover 增量绝对值上限

# 2026-09-30 新增增量模式参数(修 carryover 顶帽失效,见 CHANGELOG_20260930):
# 原实现把「累计条数×系数」当目标值,长疗程 S01 就顶 CAP_SLOW、之后差分恒 0。
# 增量模式改为「本会话新增条数×小系数」累加进累计值,总量仍受 CAP_SLOW 限制,
# 但不会在长疗程里 S01 顶格后失效。系数同向缩到 1/4(条数从累计→每场新增
# 约 1-3 条,等效总速度与原意图接近)。
INSIGHT_PER_VERTICAL_INC = 0.3    # 本会话每条新增纵向概念化 → +insight
DISTORTION_PER_AUTO_INC = -0.25  # 本会话每条新增自动思维 → −distortion
# 本会话 negativity 残留:把「会谈末情绪离画像基线有多远」按比例带进下一场,
# 修 negativity 无跨会话残留(上次哭到 98 这周像没事人)。
NEGATIVITY_RESIDUAL = 0.35


def _clip(v: float, lo: float = -CAP_SLOW, hi: float = CAP_SLOW) -> float:
    return max(lo, min(hi, v))


def build_carryover_from_reflect(state: Any, *, initial_severity: float,
                                 base_negativity: float,
                                 new_vertical: int | None = None,
                                 new_auto: int | None = None,
                                 prev_carryover: dict | None = None,
                                 session_end_negativity: float | None = None
                                 ) -> dict:
    """由 CourseState 当前快照算 carryover 的**累计目标值**(相对画像基线)。

    state: tiered_bench synth.state.CourseState(只看 horizontal/vertical/severity)。
    initial_severity: 画像初始 severity(runner 里 persona.initial_severity)。
    base_negativity: 画像基线 negativity(profile_init 里 (SAS+SDS)/2 那一步),
                     用来把 severity(0-10)换算成 negativity(0-100)的偏移量。

    返回 {"insight","distortion","negativity"} 累计值——PatientCourse.end_session
    要的是增量,这里给累计,增量在 CoursePatientAdapter.end 里做差分。

    2026-09-30 起支持增量模式:传入 new_vertical/new_auto(本会话新增条数)、
    prev_carryover(此前累计)、session_end_negativity(本场末情绪快变量值)时,
    按「新增量×小系数」累计,修长疗程顶帽失效;negativity 同时带跨会话残留。
    缺省(全 None)回退旧行为(累计条数×系数),保持向后兼容。
    """
    if prev_carryover is not None:
        # 增量模式:只算本会话新增的贡献,在 prev 基础上累计,总封顶 CAP_SLOW。
        nv = max(0, int(new_vertical or 0))
        na = max(0, int(new_auto or 0))
        insight = _clip(prev_carryover["insight"]
                        + INSIGHT_PER_VERTICAL_INC * nv, 0, CAP_SLOW)
        distortion = _clip(prev_carryover["distortion"]
                           + DISTORTION_PER_AUTO_INC * na, -CAP_SLOW, 0)
        # severity 映射(病程好转压 negativity)+ 会谈末情绪残留(抑郁/激动带入下周)。
        severity_now = getattr(state, "severity", initial_severity)
        sev_neg = -100.0 * (initial_severity - severity_now) / 9.0
        resid = (NEGATIVITY_RESIDUAL * (session_end_negativity - base_negativity)
                 if session_end_negativity is not None else 0.0)
        negativity = _clip(sev_neg + resid, -CAP_SLOW, CAP_SLOW)
        return {"insight": insight, "distortion": distortion,
                "negativity": negativity}

    # 旧行为(累计条数×系数):保留给不传新参数的调用方。
    n_vertical = sum(len(v) for v in state.vertical.values())
    n_auto = len(state.horizontal.get("自动思维", []))
    insight = _clip(INSIGHT_PER_VERTICAL * n_vertical, 0, CAP_SLOW)
    distortion = _clip(DISTORTION_PER_AUTO * n_auto, -CAP_SLOW, 0)
    severity_now = getattr(state, "severity", initial_severity)
    target = base_negativity - 100.0 * (initial_severity - severity_now) / 9.0
    negativity = _clip(target - base_negativity, -CAP_SLOW, CAP_SLOW)
    return {"insight": insight, "distortion": distortion, "negativity": negativity}


def render_recap(state: Any, history: List[Tuple[str, str]]) -> str:
    """从 CourseState + 本会话对话渲一段【历史会话概览】摘要(患者视角记忆)。

    只写患者"自己记得"的东西:谈了什么话题、咨询师布置了什么、自己的状态。
    不写上帝视角的 gate/phase/trust。
    """
    bits: list[str] = []
    h_auto = state.horizontal.get("自动思维", [])
    if h_auto:
        bits.append("聊到了:" + "/".join(h_auto[-3:]))
    new_events = [e["type"] for e in state.events
                  if e.get("session") == state.session_index]
    if "homework_assigned" in new_events:
        g = state.active_goal()
        if g is not None:
            bits.append(f"咨询师布置了作业:{g.desc}")
    if "technique_completed" in new_events:
        bits.append("这次做了一些练习/技术")
    sev = getattr(state, "severity", None)
    if sev is not None:
        bits.append(f"会谈结束时状态 {sev:.1f}/10")
    # 兜底:实在没有结构化产物,就拿来访者自己最后两句话当记忆
    if not bits:
        said = [c for r, c in history if r == "client"]
        if said:
            bits.append("最后说到:" + said[-1][:40])
    return ";".join(bits) or "(这次谈得不多)"


def homework_from_reflect(state: Any) -> list[str]:
    """本会话布置的作业(给下一次【上轮作业】)。"""
    evs = {e["type"] for e in state.events if e.get("session") == state.session_index}
    if "homework_assigned" not in evs:
        return []
    # noqa below keeps the source verbatim: the comprehension rebinds ``g``, so every goal passes
    # the filter. Callers that pass ``homework`` to end() never reach this; see user/patient_env/README.md.
    g = state.active_goal()  # noqa: F841
    return [f"{g.desc}" for g in state.goals
            if g.goal_id == (g.goal_id if g else None)] or []


# ---- 3. runner 注入点 ------------------------------------------------------

class CoursePatientAdapter:
    """tiered_bench runner 的 patient_turn 替换物。

    一个 adapter 对应一个 (persona, course);runner 每 session 调
    begin/patient_turn×N/end。内部持有 PatientCourse,跨 session 持久。
    """

    def __init__(self, persona_v2: dict, *, client: Any, model: str,
                 base_negativity: float, initial_severity: float,
                 temperature: float = 0.8, gap_weeks: float = 1.0,
                 max_turns: int = 30, base_url: str | None = None,
                 api_key: str = "EMPTY", enable_thinking: bool = True) -> None:
        self._no_think = not enable_thinking
        self.course = PatientCourse(persona_v2, client=client, model=model,
                                    temperature=temperature, gap_weeks=gap_weeks,
                                    max_turns=max_turns)
        self.base_negativity = base_negativity
        self.initial_severity = initial_severity
        self._prev_carryover = {"insight": 0.0, "distortion": 0.0, "negativity": 0.0}
        # 同步 OpenAI client 跨线程使用会死锁(httpx 绑定创建线程)。worker 线程里
        # 须用线程内新建的 client;记下 base_url 以便现场重建。
        self._base_url = base_url or getattr(client, "base_url", None)
        self._api_key = api_key
        self._model = model
        # 本 session 开场时的累计条数快照,end() 用差值算「本会话新增条数」
        self._n_vertical0 = 0
        self._n_auto0 = 0

    # session 边界 ----------------------------------------------------------
    def begin(self, state: Any) -> None:
        """runner.run_session 开头调。state.session_index 已由 runner 自增。"""
        self.course.begin_session()
        self._n_vertical0 = sum(len(v) for v in state.vertical.values())
        self._n_auto0 = len(state.horizontal.get("自动思维", []))

    async def patient_turn(self, state: Any,
                           history: List[Tuple[str, str]]) -> str:
        """与原 synth.patient.patient_turn 同签名去掉 persona/complete_fn——
        runner 那一行改成 `p = await adapter.patient_turn(state, history)`。
        history 最后一条是咨询师刚说的话。
        """
        env = self.course.env
        assert env is not None, "begin() first"
        counselor_msg = history[-1][1] if history else None

        def _run():
            # worker 线程:换一个本线程内新建的同步 client,避免跨线程死锁。
            # 仅当拿到真 base_url(字符串)才重建——桩 client(MagicMock)的
            # getattr(...,'base_url') 会返回 MagicMock 而非 None,str() 后成非法 URL,
            # 重建必失败;桩场景直接复用 env.client(MagicMock 线程安全)。
            if isinstance(self._base_url, str):
                env.client = OpenAI(base_url=self._base_url, api_key=self._api_key,
                                    timeout=180.0)
            if self._no_think:
                env._extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
            return env.reset() if counselor_msg is None else env.step(counselor_msg)

        # ponytail: 患者侧偶发返回未闭合/非法 JSON,env 内部重试 3 次仍失败会抛
        # PatientResponseError。这里兜底为一句符合画像的低唤醒含混应答,让长流程不中断;
        # 该轮状态(deltas)仍是 env 上一步累计值,语义可接受。若此类错误频繁出现,应升级
        # 患者模型或收紧其 JSON 输出提示,而非扩大兜底。
        try:
            reply = await asyncio.to_thread(_run)
        except Exception as e:
            if not isinstance(e, PatientResponseError):
                raise
            print(f"  [warn] patient_turn 患者输出非法,使用兜底应答: {e}")
            return "嗯……我说不太清。"
        return reply.patient_utterance

    def end(self, state: Any, history: List[Tuple[str, str]], *,
            recap_text: str | None = None,
            homework: list[str] | None = None) -> Recap:
        """runner.run_session 末尾调。产出 recap,并把累计 carryover 差分成增量喂回
        PatientCourse(env.end_session_review 只接受增量,见 patient_env_v2)。

        recap_text/homework 给了就替代 render_recap/homework_from_reflect:
        evolve_course_states 传 summary 的摘要与作业,让 bake 时患者记得的上次
        内容与 rollout 时(history_list/homework_assigned)逐字相同。"""
        new_vertical = max(0, sum(len(v) for v in state.vertical.values())
                           - self._n_vertical0)
        new_auto = max(0, len(state.horizontal.get("自动思维", []))
                       - self._n_auto0)
        session_end_neg = (self.course.env.state.emotion_negativity
                           if self.course.env is not None else None)
        target = build_carryover_from_reflect(
            state, initial_severity=self.initial_severity,
            base_negativity=self.base_negativity,
            new_vertical=new_vertical, new_auto=new_auto,
            prev_carryover=self._prev_carryover,
            session_end_negativity=session_end_neg)
        review = clip_session_review({
            "insight_delta": target["insight"] - self._prev_carryover["insight"],
            "distortion_delta": target["distortion"] - self._prev_carryover["distortion"],
            "negativity_carryover": target["negativity"] - self._prev_carryover["negativity"],
        })
        recap = Recap(session_index=state.session_index,
                      recap=(recap_text if recap_text is not None
                             else render_recap(state, history)),
                      homework=(list(homework) if homework is not None
                                else homework_from_reflect(state)),
                      review=review)
        self.course.end_session(recap)
        # Track what was actually applied, not the unclipped target.  Otherwise
        # PatientCourse.carryover and this producer's baseline diverge after the
        # first clipped jump, making the following session's delta incorrect.
        self._prev_carryover = {
            "insight": self._prev_carryover["insight"]
                       + review["insight_delta"],
            "distortion": self._prev_carryover["distortion"]
                          + review["distortion_delta"],
            "negativity": self._prev_carryover["negativity"]
                          + review["negativity_carryover"],
        }
        return recap

    # 对账/落盘 -------------------------------------------------------------
    def trajectory(self) -> dict:
        return {**self.course.trajectory(),
                "base_negativity": self.base_negativity,
                "initial_severity": self.initial_severity}
