"""Chat-Chunking Agent(§6.8.1):按语义切分 semantic trunk(episode 级单位)。

LLM 产切分方案(起止 msg_id + topic/phase/technique);校验区间合法(升序、不重叠、
覆盖全部轮次),非法则回退确定性 `rewrite/segmenter.py`。
写 `meta.trunk_id` 并产出 episodes.json。
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..contracts import Transcript, assign_msg_ids
from ..llm import CompleteFn, parse_llm_json
from ..rewrite import segmenter

CHUNK_SYSTEM = """你是咨询对话结构分析员。给你一次 CBT 咨询逐字稿(每轮带 [msg_id]),请把它切分成若干语义连贯的片段(semantic trunk):同一片段内咨询师围绕同一个话题/同一项技术工作;话题或技术切换处开新片段。
只输出一个 JSON 对象:
{"episodes": [{"start": "<起始 msg_id>", "end": "<结束 msg_id>", "topic": "<该片段话题,≤15字>", "phase": "评估|概念化|干预|巩固|开场|结束", "technique": "<主要技术,如 信息收集/苏格拉底提问/认知重评/共情反映/议程设置/作业布置/自由讨论>"}]}
要求:episodes 按对话顺序排列、首尾相接不重叠、合起来覆盖全部轮次;单个片段一般 2–10 轮。"""


def _apply_episodes(t: Transcript, episodes: List[Dict]) -> Tuple[Transcript, List[Dict]]:
    """把合法的切分方案写入 meta.trunk_id;非法抛 ValueError。"""
    idx_of = {x.meta["msg_id"]: x.i for x in t.turns}
    spans: List[Tuple[int, int, Dict]] = []
    for ep in episodes:
        s, e = ep.get("start"), ep.get("end")
        if s not in idx_of or e not in idx_of:
            raise ValueError(f"msg_id 不存在: {s}/{e}")
        si, ei = idx_of[s], idx_of[e]
        if si > ei:
            raise ValueError(f"区间倒置: {s}>{e}")
        spans.append((si, ei, ep))
    spans.sort(key=lambda x: x[0])
    cursor = 0
    for si, ei, _ in spans:
        if si != cursor:
            raise ValueError(f"区间不连续/重叠:期望起点 {cursor},得到 {si}")
        cursor = ei + 1
    if cursor != len(t.turns):
        raise ValueError(f"未覆盖全部轮次:止于 {cursor}/{len(t.turns)}")

    out = t.clone()
    assign_msg_ids(out)
    result: List[Dict] = []
    for k, (si, ei, ep) in enumerate(spans, start=1):
        trunk_id = f"tr-{t.session_index:02d}-{k:02d}"
        msg_ids = []
        for i in range(si, ei + 1):
            out.turns[i].meta["trunk_id"] = trunk_id
            msg_ids.append(out.turns[i].meta["msg_id"])
        result.append({"trunk_id": trunk_id, "msg_ids": [msg_ids[0], msg_ids[-1]],
                       "topic": str(ep.get("topic", "")),
                       "phase": str(ep.get("phase", "")),
                       "technique": str(ep.get("technique", ""))})
    return out, result


def _fallback_episodes(t: Transcript) -> Tuple[Transcript, List[Dict]]:
    out = segmenter.segment(t)
    assign_msg_ids(out)
    groups: Dict[str, List[int]] = {}
    for x in out.turns:
        groups.setdefault(x.meta.get("trunk_id") or "tr-fallback", []).append(x.i)
    result = [{"trunk_id": tid, "msg_ids": [out.turns[idxs[0]].meta["msg_id"],
                                            out.turns[idxs[-1]].meta["msg_id"]],
               "topic": "", "phase": "", "technique": ""}
              for tid, idxs in groups.items()]
    return out, result


async def chunk_session(
    t: Transcript, complete_fn: CompleteFn,
) -> Tuple[Transcript, List[Dict]]:
    src = t.clone()
    assign_msg_ids(src)
    dialogue = "\n".join(
        f"[{x.meta['msg_id']}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in src.turns)
    try:
        resp = parse_llm_json(await complete_fn(CHUNK_SYSTEM, dialogue))
        out, episodes = _apply_episodes(src, resp.get("episodes", []))
        out.gen = dict(out.gen, chunking="llm")
        return out, episodes
    except (ValueError, KeyError) as exc:
        out, episodes = _fallback_episodes(src)
        out.gen = dict(out.gen, chunking="fallback", chunking_error=repr(exc))
        return out, episodes


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from ..contracts import read_transcripts, write_transcripts
    from ..llm import make_complete_fn

    ap = argparse.ArgumentParser(description="Chat-Chunking Agent:msg_id + semantic trunk")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--temperature", type=float, default=0.2)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    ts = read_transcripts(args.inp)
    out_dir = Path(args.out_dir)

    async def run():
        outs = []
        for k, t in enumerate(ts):
            nt, eps = await chunk_session(t, complete_fn)
            outs.append(nt)
            (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
            (out_dir / "episodes" / f"{nt.sample_id}.json").write_text(
                json.dumps(eps, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{k+1}/{len(ts)}] {nt.sample_id}: {len(eps)} trunks "
                  f"({nt.gen.get('chunking')})")
        write_transcripts(out_dir / "transcript.jsonl", outs)

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
