<div align="center">

<h1>
  🧠 Omni-PsyBench
</h1>

<p><strong>Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling</strong></p>

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11+-0084FF?style=flat-square&logo=python&logoColor=white" />
  <img alt="OpenAI-Compatible" src="https://img.shields.io/badge/OpenAI-Compatible-412991?style=flat-square&logo=openai&logoColor=white" />
  <a href="https://github.com/Lingxi-mental-health/Omni-PsyBench"><img alt="GitHub repository" src="https://img.shields.io/badge/GitHub-Omni--PsyBench-181717?style=flat-square&amp;logo=github" /></a>
  <a href="https://huggingface.co/datasets/Lyncia/omni-psybench-dataset"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat-square&amp;logo=huggingface" /></a>
  <a href="https://arxiv.org/abs/2612.28948v1"><img alt="arXiv 2612.28948v1" src="https://img.shields.io/badge/arXiv-2612.28948v1-B31B1B?style=flat-square&amp;logo=arxiv" /></a>
</p>

<p>
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

</div>

---

Omni-PsyBench 用 30 个模拟来访者画像评测多次会谈中的咨询表现。仓库另含独立的 PsychEval 评分工具。


## 安装与离线验证

在仓库根目录使用 Python 3.11 或更高版本。离线测试使用合成样例，无需密钥。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e './benchmarks/omni_psybench[live,course,dotenv]'
(cd benchmarks/omni_psybench && python -m omnieval.dynamic --config configs/dynamic/dynamic_smoke.yaml --run-dir ../../runs/dynamic_smoke)
```

打开 `runs/dynamic_smoke/report.html` 查看流程测试结果。正式评测前请按 [.env.example](.env.example) 导出环境变量，设置 `COUNSELOR_MODEL`、来访者服务地址和所需密钥。检查[协议](benchmarks/omni_psybench/configs/dynamic/dynamic_omni_psybench30.yaml)中的督导与评分模型。在线调用可能产生费用。

## 运行评测

### Omni-PsyBench

请先在 [Hugging Face 数据集页面](https://huggingface.co/datasets/Lyncia/omni-psybench-dataset) 申请访问。人工审核通过后，在仓库根目录运行以下命令，使用获批账号的只读令牌登录。[下载脚本](scripts/download_profiles.py) 列出 30 个画像 ID，核对画像数量、ID 和顺序后自动恢复本地评测输入。

```bash
python -m pip install 'huggingface_hub==0.33.0'
huggingface-cli login
python scripts/download_profiles.py
```

自有内容采用 [CC BY-NC 4.0](LICENSE) 许可，CPsyCounR 衍生材料除外。原始案例请向 [CPsyCounR](https://huggingface.co/datasets/CAS-SIAT-XinHai/CPsyCounR) 申请。请遵守数据卡中的第三方条款，勿公开上传画像或对话。

```bash
bash scripts/run_omni_psybench.sh
```

30 位模拟来访者各自完成最多 12 次会谈、每次 45 轮的疗程。督导模型判断阶段切换并撰写会谈
小结，咨询师只看到小结，看不到此前的原始转录。

| 阶段 | 指标 |
|------|------|
| S1 概念化 | WAI、TES、CCC-RS、目标形成 |
| S2 干预 | WAI、TES、CTRS |
| S3 巩固 | WAI、TES、目标达成 |

`Overall` 为 S1–S3 的等权平均（0–10）。CCC-RS、目标形成、目标达成、CCS-R、危机处理、
结束成功率与来访者侧指标单独成列，不计入 `Overall`。

### PsychEval

```bash
bash scripts/run_psycheval.sh "/absolute/path/to/runner-output"
```

最多 20 次会谈、每次 45 轮，会谈小结由模型生成，开启技巧检索，判官为 Gemini-3-Flash。
100 个评测画像取自五个流派各自按 id 排序的前 20 个。预注册的主指标是两个来访者侧指标在
误差校正评分下的均值。

---

[Omni-PsyBench](benchmarks/omni_psybench/README.md) · [Profiles](profiles/README.md) · [PsychEval](benchmarks/psycheval/README.md)

## 📚 引用

[Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling](https://arxiv.org/abs/2612.28948v1)

```bibtex
@misc{xu2026omnipsybench,
  title         = {{Omni-PsyBench}: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session Counseling},
  author        = {Shihao Xu and Mingcong Zuo and Xinying Zhang and Zhenlin Zhang and
                   Jiani Cheng and Wenbo Wang and Weiling Chen and Yuqi Zhang and
                   Yuting Yan and Jingwen Jin and Haiyang Geng and Dongjie Tao and Minghao Wang},
  year          = {2026},
  eprint        = {2612.28948v1},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.28948v1}
}
```
