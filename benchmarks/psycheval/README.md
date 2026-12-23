# PsychEval

多 session 咨询评测：5 人格 × 多病种 × 多 session，22 维度评分。

## 目录

```
psycheval/
├── src/
│   ├── eval/                    # 评测框架（main / orchestrator / methods）
│   │   ├── main.py
│   │   ├── core/                # base + schemas + chat_client
│   │   ├── methods/
│   │   │   ├── counselor/       # 13 项：CTRS/MITI/WAI/TES/PSC/HTAIS/EFT-TFS/...
│   │   │   ├── client/          # 9 项量表：PANAS/BDI-II/PHQ-9/STAI/SCL-90/SRS/IPO/CCT/SFBT
│   │   │   └── rro.py           # 过程奖励
│   │   ├── manager/             # evaluation_orchestrator
│   │   └── io/                  # config_loader + input_adapter
│   └── shared/
├── prompts/
│   ├── eval/                    # 22 个指标的 LLM-as-Judge prompt
│   └── public/
├── configs/
│   ├── runtime/                 # eval_default.yaml + eval_qwen3-8b.yaml
│   └── datasets/                # psycheval / cbt_3cases / pilot_5x3 等
└── data/
```

## 评测维度

**咨询师（13）**：CTRS, MITI, WAI, TES, PSC, HTAIS, EFT-TFS, dialogue_grounding, dialogue_planning, dialogue_redundancy, plan_consistency, human_eval, human_vs_llm

**来访者量表（9）**：PANAS, BDI-II, PHQ-9, STAI, SCL-90, SRS, IPO, CCT, SFBT

**过程**：RRO

## 跑

```bash
export OPENROUTER_KEY=sk-or-...

python -m src.eval \
  --config configs/runtime/eval_default.yaml \
  --input <path to runner output>
```

对话由外部 E0 runner 或父仓 C1 → C4-P 适配器提供；本分支不包含旧咨询师实现或 PsychAgent runner。

## 配置

| 文件 | 用途 |
|---|---|
| `configs/runtime/eval_default.yaml` | 主评测配置 |
| `configs/runtime/eval_qwen3-8b.yaml` | Qwen3-8B 配置 |
| `configs/datasets/psycheval.yaml` | 主案例池 |
| `configs/datasets/psycheval_full390.yaml` | 390 case 全量 |
