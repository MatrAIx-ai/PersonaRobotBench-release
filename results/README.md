# Recorded evaluation cohorts

These results were produced before the November 26 scene update. The task registry and persona IDs let readers associate them with the catalog. The scene version, controller, inference transport, effort and budgets are properties of the recorded cohort. See [Evaluation](../docs/evaluation.md) and the [project website and paper overview](https://hhd000exe.github.io/PersonaRobotBench-website/).

| Policy and configuration | Trials | Seeds | Rule A / strict | Rule B | Persona table |
|---|---:|---|---:|---:|---|
| Gemini 4, medium | 2,170 | 100–109 | 32.49% | 31.19% | [CSV](gemini-4-medium/persona-counts.csv) |
| Claude Opus 5.5, high, API | 2,170 | 100–109 | 31.73% | 30.38% | [CSV](claude-opus-5.5-high-api/personas.csv) |
| Claude Opus 5.5, high, CLI | 2,170 | 100–109 | 31.20% | 30.30% | [CSV](claude-opus-5.5-high-claude-code/personas.csv) |
| DeepSeek V4.1 Flash, high, WorkBuddy gateway, 150 s simulation budget | 2,170 | 100–109 | 14.85% | — | [CSV](deepseek-v4.1-flash-sim150/personas.csv) |
| Fable 5.2, medium | 651 | 100–102 | 32.89% | 31.22% | [CSV](fable-5.2-medium/persona-counts.csv) |
| Astra High continuation, CPU PhysX, mixed input formats | 1,519 | 103–109 | 30.26% | 29.55% | [CSV](astra-high-cpu-seeds103-109-20261113/persona-counts.csv) |

Rates are task-macro aggregates from the original reports. The DeepSeek archive reports 14.65% per-trial micro-average. The Fable row covers three seeds per persona. The Astra row covers the seven continuation seeds, including two losslessly reencoded drawing inputs. It has its own [aggregate report](astra-high-cpu-seeds103-109-20261113/summary.json) and [task table](astra-high-cpu-seeds103-109-20261113/task-rates.csv). The paper's pooled Astra cohort also includes the earlier 651 trials from seeds 100–102. The CSVs contain aggregate persona records. For Opus, the Rule B rates come from the original reports linked in the source revision.

The [source revision for the summaries](https://github.com/HHD000EXE/PersonaRobotBench/blob/e267a05dc680a9b1a89c8f504cf3477d53be2a74/docs/evaluation.md) records the original protocol and links to the source reports.
