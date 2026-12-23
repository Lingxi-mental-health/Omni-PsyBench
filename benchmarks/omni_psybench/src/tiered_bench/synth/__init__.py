"""轨A-lite:Counselor×Patient 双 Agent 正向合成引擎(§3.6 四阶段退出门控参考实现)。

模块:
- personas   来访者画像(L0 冻结核 / L1 必答 / L2 引出型 / 说话风格)
- profiles   咨询师能力配置(T3/T2/T1:允许-禁止清单 + gate 模式,配置即台账)
- state      CourseState(概念化槽位/问题/目标/议程/门控轨迹/疗效)
- gates      四阶段退出门控(AssessmentExit/GoalAlignment/GoalAttainment/ConsolidationExit)
- patient    Patient Agent(信息披露门控)
- counselor  Counselor Agent(阶段化 + 能力约束 + reflect 概念化更新)
- runner     session/course 循环、疗效涌现规则、三契约落盘

与 cbt_agent_demo 的关系:本实现是设计文档 §3.6 的最小参考实现,面向评测集合成;
能力开关与 gate 语义与 cbt_agent_demo 四阶段改造(P0-P2)共享同一规格,可移植。
"""
