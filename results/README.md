# Recorded evaluation cohorts

These Stage 2 cohorts ran on pre-v1 task snapshots. The task registry and persona IDs identify the corresponding Task100 cases. Each cohort uses structured simulator state and high-level skill requests executed by the benchmark controller. Trial budget, controller revision, provider, reasoning effort and harness settings vary across cohorts. See the [evaluation guide](../docs/evaluation.md), [public leaderboard](https://matraix-ai.github.io/PersonaRobotBench-website/#leaderboard) and [paper](https://arxiv.org/abs/2612.01475).

| Policy and configuration | Trials | Seeds | Rule A / strict | Rule B | Persona table |
|---|---:|---|---:|---:|---|
| Gemini 4, medium | 2,170 | 100–109 | 32.49% | 31.19% | [CSV](gemini-4-medium/persona-counts.csv) |
| Claude Opus 5.5, high, API | 2,170 | 100–109 | 31.73% | 30.38% | [CSV](claude-opus-5.5-high-api/personas.csv) |
| Claude Opus 5.5, high, CLI | 2,170 | 100–109 | 31.20% | 30.30% | [CSV](claude-opus-5.5-high-claude-code/personas.csv) |
| DeepSeek V4.1 Flash, high, WorkBuddy gateway, 150 s simulation budget | 2,170 | 100–109 | 14.85% | — | [CSV](deepseek-v4.1-flash-sim150/personas.csv) |
| Fable 5.2, medium | 651 | 100–102 | 32.89% | 31.22% | [CSV](fable-5.2-medium/persona-counts.csv) |
| Astra High continuation, CPU PhysX, mixed input formats | 1,519 | 103–109 | 30.26% | 29.55% | [CSV](astra-high-cpu-seeds103-109-20261113/persona-counts.csv) |

Rates are task-macro aggregates from the original reports. The DeepSeek archive reports 14.65% per-trial micro-average. The Fable row covers three seeds per persona. The Astra row covers the seven continuation seeds, including two losslessly reencoded drawing inputs. It has its own [aggregate report](astra-high-cpu-seeds103-109-20261113/summary.json) and [task table](astra-high-cpu-seeds103-109-20261113/task-rates.csv). The paper's pooled Astra cohort also includes the earlier 651 trials from seeds 100–102. The CSVs contain aggregate persona records. For Opus, the Rule B rates come from the original reports at the source revision below.

The historical Opus CLI cohort allowed up to 10 model decisions. DeepSeek used a 150-second simulated-time limit, up to 5 model requests and 64 skills. The [current model-rollout command](../docs/model_rollouts.md) defines its own budgets for new experiments. The source revision for these summaries is `e267a05dc680a9b1a89c8f504cf3477d53be2a74`.
