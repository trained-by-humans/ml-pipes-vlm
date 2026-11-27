# Benchmark changelog

Significant changes to benchmark results, protocols, tooling and documentation,
reconstructed primarily from Git history. Dates use commit author dates; saved
run IDs can have earlier inference dates. Entries summarize related commits
rather than treating every report/chart regeneration as a separate change.

[Current results](README.md) · [Methodology](methodology.md) ·
[Full benchmark history](https://github.com/trained-by-humans/vlm-tasks/commits/main/benchmarks)

## 2026-11-25

- **Results:** added local **Gemma 3 4B** results across all seven task variants,
  with its Transformers configuration, raw response journals, environment/setup
  snapshots, model profile and refreshed comparison tables/charts.
  ([4b62a67](https://github.com/trained-by-humans/vlm-tasks/commit/4b62a67))
- **Fixed:** report generation now preserves valid charts for previously
  rendered runs when another run is added or still incomplete. Pending runs
  appear in the available task tables with an explicit awaiting-charts notice.
  ([9c2a3f7](https://github.com/trained-by-humans/vlm-tasks/commit/9c2a3f7))

## 2026-11-23

- **Changed:** separated run selection from model configuration. Dataset
  preparation and both inference runners use `--tasks` and
  `--samples-per-task`; model configs contain model settings, while resolved
  task/sample choices are saved in each run's `config.json`. Defaults remain
  all task variants and 100 samples per variant.
  ([2e9a66d](https://github.com/trained-by-humans/vlm-tasks/commit/2e9a66d))
- **Maintenance:** consolidated segment-usage verification and aggregation in
  `combine_runs.py` and simplified handling of validated run segments.
  ([b57ef43](https://github.com/trained-by-humans/vlm-tasks/commit/b57ef43),
  [be59d47](https://github.com/trained-by-humans/vlm-tasks/commit/be59d47))
- **Documentation:** added and expanded guidance on discounted service tiers,
  background requests and provider batch APIs under **Future improvements**.
  These entries describe proposed execution workflows, not implemented batch
  or background runners. Reordered the methodology so run parameters precede
  reproduction instructions.
  ([5ce5c3b](https://github.com/trained-by-humans/vlm-tasks/commit/5ce5c3b),
  [d2de5d3](https://github.com/trained-by-humans/vlm-tasks/commit/d2de5d3),
  [536141c](https://github.com/trained-by-humans/vlm-tasks/commit/536141c))

## 2026-11-20

- **Protocol:** standardized the shared caption instruction to exactly one
  sentence of **10–15 words** describing the main visible subject and action.
  Added task context forwarding and instructions for reproducing historical
  reports. Earlier recorded caption results retain their original prompts;
  regenerating a report does not rerun inference or apply the new instruction
  to those saved predictions.
  ([7ffa8c5](https://github.com/trained-by-humans/vlm-tasks/commit/7ffa8c5))
- **Changed:** moved model configuration and task definitions into
  `setup/model-configs/` and `setup/task-specs/`. Task specs became the shared
  source for task ordering, metric labels, chart axes and task settings.
  ([3b83ab9](https://github.com/trained-by-humans/vlm-tasks/commit/3b83ab9))
- **Reproducibility:** introduced explicit model-config/task-spec revisions,
  saved setup snapshots and revision checks for resume and run combination.
  Separated snapshots from result artifacts under `setup_snapshots/`, with
  compatibility for older run layouts.
  ([0d920f1](https://github.com/trained-by-humans/vlm-tasks/commit/0d920f1),
  [4e68bea](https://github.com/trained-by-humans/vlm-tasks/commit/4e68bea))
- **Changed:** moved shared prompt context, detection matching IoU and caption
  tokenizer settings into task specs rather than model configs. Refreshed the
  methodology around the resulting setup and execution workflow.
  ([08382fb](https://github.com/trained-by-humans/vlm-tasks/commit/08382fb),
  [dce100d](https://github.com/trained-by-humans/vlm-tasks/commit/dce100d))
- **Removed:** deleted `run_token_budget.py` and `report_token_budget.py` from
  the core benchmark tooling. One-off token-budget investigations are documented
  separately under the repository-root `experiments/` convention.
  ([bfe307b](https://github.com/trained-by-humans/vlm-tasks/commit/bfe307b))

## 2026-11-19

- **Results:** added **Claude Fable 5.2** on Bedrock and refreshed reports/charts.
  The run uses prompted structured output and recorded adaptive-thinking
  settings. Its 10-sample pilot and 90-sample continuation were combined into
  the 100-sample-per-variant result without repeating the pilot requests.
  ([78542c7](https://github.com/trained-by-humans/vlm-tasks/commit/78542c7))
- **Added:** `combine_runs.py` verifies consecutive frozen subsets and replays
  their saved predictions through public validators. It recomputes corpus
  metrics rather than averaging segment scores, preserves source runs/hashes,
  and combines recorded usage and sample-weighted live inference latency.
  Bedrock runs also gained configurable thinking settings.
  ([78542c7](https://github.com/trained-by-humans/vlm-tasks/commit/78542c7))

## 2026-11-18

- **Added:** provider-native JSON Schema output for Bedrock benchmark runs via
  `output_mode="native"`, alongside the existing prompted mode. Saved metadata
  and request records identify the mode and transmitted native schema; report
  and comparison labels distinguish these configurations.
  ([40fece2](https://github.com/trained-by-humans/vlm-tasks/commit/40fece2))
- **Results:** added a separate **Qwen3-VL-235B native JSON Schema** run, with
  raw responses and refreshed model/task views.
  ([3cd1a53](https://github.com/trained-by-humans/vlm-tasks/commit/3cd1a53))

## 2026-11-17

- **Results:** added **Qwen3-VL-235B with up to two correction retries** as a
  distinct run, including response journals and refreshed charts/tables.
  ([afaa52d](https://github.com/trained-by-humans/vlm-tasks/commit/afaa52d))
- **Execution:** made the retry allowance configurable in both runners,
  separated syntax/schema/constraint response errors, and recorded all attempted
  corrections, including attempts without returned usage. Added task-boundary
  resume with configuration, manifest and completed-journal checks.
  ([0eb2902](https://github.com/trained-by-humans/vlm-tasks/commit/0eb2902))
- **Reporting:** added requests per evaluated sample, explicit retry-variant
  labels and clearer failure/cap/token/cost definitions. Improved run selection
  for on-demand comparisons and shared deterministic model colors.
  ([05505a3](https://github.com/trained-by-humans/vlm-tasks/commit/05505a3))
- **Cleanup:** removed obsolete benchmark experiments and failed run artifacts
  from the published benchmark area; documented the separate location for
  one-off investigations.
  ([00332b5](https://github.com/trained-by-humans/vlm-tasks/commit/00332b5))

## 2026-11-13

- **Initial suite:** introduced reproducible dataset preparation, local
  Transformers and Bedrock runners, saved predictions/usage/provenance, and
  generated Markdown, CSV and chart reports. The suite covers classification,
  detection, box/point grounding, attributes, VQA and captioning: seven variants
  across six task families, with 100 samples per variant.
  ([f0b012d](https://github.com/trained-by-humans/vlm-tasks/commit/f0b012d))
- **Results:** published the initial **Qwen3-VL-2B**, **Qwen3-VL-235B**,
  **Gemma 3 27B** and **Kimi K3.1** runs, whose saved IDs are dated November 12.
  ([f0b012d](https://github.com/trained-by-humans/vlm-tasks/commit/f0b012d))
- **Reporting:** improved model/task navigation and chart-grid labels, and
  standardized accuracy and IoU-threshold notation.
  ([7696d28](https://github.com/trained-by-humans/vlm-tasks/commit/7696d28),
  [ed61cdd](https://github.com/trained-by-humans/vlm-tasks/commit/ed61cdd))
- **Added:** on-demand two-model comparison reports with an overlaid radar
  chart and metric table, generated locally from saved runs.
  ([bcccb81](https://github.com/trained-by-humans/vlm-tasks/commit/bcccb81))
