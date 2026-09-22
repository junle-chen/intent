# Evaluation inputs

The main benchmark has **414 source tasks**: Actions 104, Code 100,
Database 107 and Math 103. Condition definitions and commands are in the
[root README](../../README.md#dataset).

| File | Purpose |
|---|---|
| [dataset.json](dataset.json) | Main multi-turn tasks and their four conditions; also supplies Original single-turn tasks and reference answers. |
| [k.json](k.json) | Depth-study events for the same 414 sources, including intermediate proposals and Neutral continuations. |
| [k_endpoint_distinct_task_ids.txt](k_endpoint_distinct_task_ids.txt) | Fixed 372-source cohort used by Accumulation; Persistence uses all 414 sources. |

The remaining single-turn inputs are [Direct Revised](../single/revised.json),
[Retained](../single/withdraw.json) and [Revised](../single/accept.json).
Their answers are resolved from the canonical dataset.
