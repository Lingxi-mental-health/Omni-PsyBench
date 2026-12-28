"""降档基础件:算子注册表(operators)+ 确定性切分器(segmenter,chunking 回退用)。

v1 单 pass 改写引擎(engine.py)与其 CLI 已于 2026-08-13 移除——生产链为
`tiered_bench/sop/` 六 Agent 管线(设计文档 §6.8)。
"""
