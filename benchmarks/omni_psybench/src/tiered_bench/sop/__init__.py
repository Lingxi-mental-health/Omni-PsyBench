"""Agent SOP 合成管线 v2(设计文档 §6.6/§6.8)。

五个职责单一的 Agent,阶段间文件通信:
scaffold(CaseFormulation)→ chunking(Chat-Chunking)→ grounding(DowngradeGrounding)
→ implement(DowngradeImplement)→ verifier(Verifier 兜底自检)。
"""
