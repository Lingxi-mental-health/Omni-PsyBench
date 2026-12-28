"""自然度后处理:消除 AI 腔与算子指纹,保持档位行为不变。

设计要点:
- 说话风格档案按 (case_id, tier, seed) 稳定选取——同一咨询师跨 session 风格一致,
  不同样本风格不同,打破跨样本同质化;
- 台账算子随 prompt 下发:润色器必须保持降档行为落地,只换说法不换水平;
- 安全回退:润色结果若长度剧变或问句丢失,保留原文并在 meta 记录拒收原因。
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Sequence, Tuple

from .contracts import Ledger, Transcript
from .llm import CompleteFn, parse_llm_json

STYLE_PROFILES: Tuple[str, ...] = (
    "语气温和偏絮叨,爱用『嗯……』『就是说』这类词开头,句子里常有小停顿和轻微重复",
    "语速快、句子短促,偶尔话说一半改口,爱用『对吧』『你懂我意思吧』确认",
    "书面语和口语夹杂,偶尔停下来找词(『那个……怎么说呢』),喜欢打生活化的比方",
    "朴实直接,用词简单接地气,偶尔冒一句家常俗语,不打官腔",
    "温柔慢热,常先把来访者的话用自己的话复述一遍再往下接,爱用『我听着的感觉是……』",
    "干脆利落但不失关心,喜欢把话拆成短句说,偶尔自问自答",
)

NATURALIZE_SYSTEM = """你是对话口语化润色器。任务:把心理咨询对话中【咨询师发言】改得像真人自然说话,消除AI腔与模板痕迹,同时严格保持每轮发言的专业水平与内容功能完全不变。
必须保持不变:
1) 每轮的功能与技术水平:是提问就还是提问(问的还是同一件事),是建议就还是建议,是断言就还是断言;不得增删任何技术环节,不得让发言变得更专业或更不专业。
2) 事实信息与称呼完全一致;伦理边界不变。
3) 每轮字数与原轮次相差不超过 ±20%。
必须改变:
4) 消除口号式套话(如『时间会冲淡一切』『机会多的是』『别给自己太大压力』这类容易反复出现的话,换成同义但更个人化、更具体的说法)。
5) 按[说话风格档案]调整语气,让整段对话像同一个真人在即兴说话:允许口语磕绊、语气词、不完整句、轻微重复;避免整齐排比和『首先/其次/总之』式结构。
6) 各轮开头方式要有变化,不要每轮用相同句式起头。
只输出一个 JSON 对象:{"rewrites": [{"i": <轮次号>, "content": "<润色后发言>"}]}"""

_Q_RE = re.compile(r"[?？]|吗")


def style_for(case_id: str, tier: str, seed: int = 0) -> str:
    digest = hashlib.sha256(f"{case_id}|{tier}|{seed}".encode()).hexdigest()
    return STYLE_PROFILES[int(digest, 16) % len(STYLE_PROFILES)]


async def naturalize_transcript(
    t: Transcript,
    ledger: Ledger,
    complete_fn: CompleteFn,
    *,
    style: str,
    seed: int = 0,
    min_len_ratio: float = 0.85,
    max_len_ratio: float = 1.35,
    banned: Sequence[str] = (),
) -> Transcript:
    rng = random.Random(seed)  # 预留:后续可用于抽样只润色部分轮次
    ops = ledger.applied_operators or []
    op_lines = "\n".join(
        f"- {op.operator_id}({op.dim}):作用于轮次 {op.turn_indices},该降档行为必须原样保留"
        for op in ops) or "(无算子,保持原有专业水平)"
    dialogue = "\n".join(
        f"[{x.i}] {'咨询师' if x.role == 'counselor' else '来访者'}: {x.content}"
        for x in t.turns)
    banned_block = ""
    if banned:
        banned_block = ("\n\n[禁用表达](本案例其他会话已反复使用,本次严禁再出现,"
                        "换成不同说法):\n" + "\n".join(f"- {p}" for p in banned))
    user = (f"[说话风格档案]\n{style}\n\n[必须保留的降档行为(算子台账)]\n{op_lines}"
            f"{banned_block}\n\n[对话原文](只润色咨询师轮)\n{dialogue}")
    resp = parse_llm_json(await complete_fn(NATURALIZE_SYSTEM, user))

    out = t.clone()
    counselor_idx = {x.i for x in t.turns if x.role == "counselor"}
    for rw in resp.get("rewrites", []):
        i = int(rw["i"])
        if i not in counselor_idx:
            continue
        new = str(rw["content"])
        old = t.turns[i].content
        ratio = len(new) / max(1, len(old))
        # 安全回退 1:长度剧变(缩水比膨胀管得更严,保 G1 字数守恒)
        if ratio < min_len_ratio or ratio > max_len_ratio:
            out.turns[i].meta["naturalize_rejected"] = "length"
            continue
        # 安全回退 2:问句轮丢失疑问
        if _Q_RE.search(old) and not _Q_RE.search(new):
            out.turns[i].meta["naturalize_rejected"] = "question_lost"
            continue
        # 安全回退 3:润色结果仍含禁用表达
        if any(p in new for p in banned):
            out.turns[i].meta["naturalize_rejected"] = "banned_phrase"
            continue
        out.turns[i].content = new
        out.turns[i].meta["naturalized"] = True
    out.gen = dict(out.gen, naturalize_style=style, naturalize_seed=seed,
                   naturalize_banned=len(banned))
    return out


def main() -> None:  # pragma: no cover - 薄封装
    import argparse
    import asyncio
    import json
    from pathlib import Path

    from .contracts import Ledger as _Ledger
    from .contracts import read_transcripts, write_json, write_transcripts
    from .llm import make_complete_fn

    ap = argparse.ArgumentParser(description="自然度后处理(消除 AI 腔/算子指纹)")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--ledgers-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.5)
    args = ap.parse_args()

    complete_fn = make_complete_fn(args.model, temperature=args.temperature)
    # 同一 (case, tier) 内按 session 顺序处理,以便累积跨 session 禁用表达
    ts = sorted(read_transcripts(args.inp),
                key=lambda x: (x.case_id, x.tier, x.session_index))
    out_dir = Path(args.out_dir)
    NGRAM, BAN_MIN, BAN_CAP = 8, 2, 30

    def shingles(text: str) -> set:
        return {text[i:i + NGRAM] for i in range(len(text) - NGRAM + 1)}

    async def run():
        outs, failed = [], []
        seen: dict = {}   # (case,tier) -> Counter(shingle -> 出现过的 session 数)
        from collections import Counter
        for k, t in enumerate(ts):
            led = _Ledger.from_dict(json.loads(
                (Path(args.ledgers_dir) / f"{t.sample_id}.json").read_text(encoding="utf-8")))
            style = style_for(t.case_id, t.tier, args.seed)
            key = (t.case_id, t.tier)
            counter = seen.setdefault(key, Counter())
            banned = [s for s, c in counter.most_common() if c >= BAN_MIN][:BAN_CAP]
            nt, last_err = None, None
            for attempt in range(2):  # 每样本至多重试 1 次
                try:
                    nt = await naturalize_transcript(
                        t, led, complete_fn, style=style,
                        seed=args.seed + k + attempt * 1000, banned=banned)
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
            if nt is None:
                failed.append((t.sample_id, repr(last_err)))
                print(f"[{k+1}/{len(ts)}] {t.sample_id} FAILED: {last_err!r}")
                continue
            sess_sh = set()
            for x in nt.turns:
                if x.role == "counselor":
                    sess_sh |= shingles(x.content)
            counter.update(sess_sh)
            led.gen["naturalize_model"] = args.model
            write_json(out_dir / "ledgers" / f"{nt.sample_id}.json", led)
            outs.append(nt)
            n_ok = sum(1 for x in nt.turns if x.meta.get("naturalized"))
            print(f"[{k+1}/{len(ts)}] {t.sample_id} naturalized {n_ok} turns "
                  f"(banned={len(banned)})")
        write_transcripts(out_dir / "transcript.jsonl", outs)
        if failed:
            print(f"failed {len(failed)}/{len(ts)}: {failed}")

    asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    main()
