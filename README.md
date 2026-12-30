# <img src="assets/mida-mark.svg" width="42" height="49" align="absmiddle" alt=""> From Queries to Missions: Learning When and What to Assess in Disaster Agents

<div align="center">
  <a href="https://openreview.net/profile?id=~Jianlong_He1">Jianlong He</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Chuanming_zhu1">Chuanming Zhu</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Liang_Liao3">Liang Liao</a><sup>2</sup>,
  <a href="https://openreview.net/profile?id=~Jing_Xiao6">Jing Xiao</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Yue_Zhou4">Yue Zhou</a><sup>3</sup>,
  <a href="https://openreview.net/profile?id=~Chaofeng_Chen1">Chaofeng Chen</a><sup>1,4,*</sup>
</div>
<div align="center">
  <sup>1</sup> School of Artificial Intelligence, Wuhan University<br>
  <sup>2</sup> Hangzhou Institute of Technology, Xidian University<br>
  <sup>3</sup> School of Geospatial Artificial Intelligence, East China Normal University<br>
  <sup>4</sup> Institute for Math and AI, Wuhan
</div>

<br/>

<div align="center">
  <a href="https://arxiv.org/abs/2612.46636"><img src="https://img.shields.io/badge/arXiv-2612.46636-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv:2612.46636"></a>&ensp;
  <a href="https://elaxegan.github.io/mida-bench/"><img src="https://img.shields.io/badge/Page-Project-blue" alt="Project page"></a>&ensp;
  <img src="https://img.shields.io/badge/Dataset-Coming%20soon-16836b" alt="Dataset: Coming soon">&ensp;
  <img src="https://img.shields.io/badge/Checkpoints-Coming%20soon-7356ad" alt="Checkpoints: Coming soon">
</div>

<br/>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/mater-demo-cover.jpg">
    <img src="assets/mater-teaser.avif" width="100%" alt="Hurricane Harvey imagery, a query and mission comparison, flood and road evidence, a detour from a candidate pickup point to Memorial Hermann Hospital, and a separate MATER stopping example">
  </picture>
</p>

<p align="center">
  <i>A Hurricane Harvey example contrasts a task-specific query with a standing mission, then links mapped impacts to a candidate hospital detour. A separate evaluation scene shows MATER stopping with an empty selection.</i>
</p>

## Benchmark

**MiDA-Bench** evaluates mission-driven disaster assessment. It provides expert-verified initiation labels for 1,359 training scenes and 500 evaluation scenes, with single images, pre/post pairs, and multi-date sequences. This code release contains the training, inference, and evaluation workflow for **MATER**, its decision-first reference agent.

### Assessment types

<p align="center">
  <img src="assets/assessment-distribution.png" width="440" alt="Assessment frequencies by type and number of warranted assessments per scene in MiDA-Bench">
</p>

Bars show the percentage of scenes in each split, with counts above the bars. BD = building damage, LE = current landslide extent, LC = landslide-related change, FE = flood extent, RI = road impact, and RB = local road blockage.

Of the 500 evaluation scenes, 188 warrant no assessment. MATER's assessment executor is trained on 1,099 tool-use and reporting trajectories.

### Dataset examples

**One flood assessment across three dates.** In Rio Grande do Sul, Brazil, Sentinel-2 imagery shows open water expanding from April to May 2024 and receding by June. The lower row highlights OPERA DSWx-HLS open-water pixels within the 1,879.29 ha observable on all three dates. The area labels give the water coverage on each observation date. Contains modified Copernicus Sentinel data (2024). [OPERA DSWx-HLS, NASA PO.DAAC](https://doi.org/10.5067/OPDSW-PL3V1)

<p align="center">
  <img src="assets/sample-sentinel-water.jpg" width="690" alt="Three Sentinel-2 observations above their open-water overlays. Open water covers 1.89 hectares on 21 April, 369.90 on 21 May, and 243.27 on 2 June.">
</p>

### Main results

Representative results on the 500-scene evaluation split (%).

| Model | Trigger Micro-F1 ↑ | Trigger Macro-F1 ↑ | Recall ↑ | FPR ↓ | KS ↑ | Final ↑ | ELH ↑ | SC ↑ | Macro-SC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5 | 68.66 | 64.67 | 62.42 | 3.69 | 45.93 | 60.33 | 66.53 | 45.51 | 39.81 |
| Gemini 3 Flash | 66.02 | 65.01 | 56.99 | 2.98 | 33.19 | 44.57 | 48.90 | 15.87 | 15.18 |
| DeepSeek-V4.1-Flash | 50.87 | 51.05 | 57.83 | 13.21 | 35.07 | 51.47 | 56.77 | 33.40 | 34.96 |
| Qwen3.5-4B | 39.34 | 39.47 | 37.58 | 10.15 | 25.47 | 34.70 | 36.07 | 4.18 | 4.87 |
| **MATER** | **88.09** | **85.22** | **89.56** | **2.62** | **71.82** | **82.70** | **86.47** | **65.97** | **57.87** |

## Installation

Use Python 3.10 or newer and a CUDA-capable GPU for local inference.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[tools,models]'
```

## Data

The dataset will be distributed separately. Use the [evaluation manifest example](configs/data.example.json) to point to the prepared bundle. Each scene entry lists its selector input, executor template, and tool configuration.

```bash
python scripts/prepare_data.py --manifest /path/to/mida-data/eval.json
```

Use this command to check the local evaluation manifest before running MATER. The [reproduction guide](docs/REPRODUCIBILITY.md#external-data-and-evaluation-interfaces) describes the bundle layout.

## Running MATER

Use the [selector](configs/models/selector.example.json) and [executor](configs/models/executor.example.json) configurations as templates for local model and adapter paths. Run both commands from the repository root with a fresh output directory for each stage.

```bash
CUDA_VISIBLE_DEVICES=0 python -m mida.agent.selector \
  --manifest /path/to/mida-data/eval.json \
  --config /path/to/configs/selector.json \
  --output runs/selector

CUDA_VISIBLE_DEVICES=0 python scripts/run_benchmark.py \
  --manifest /path/to/mida-data/eval.json \
  --generator /path/to/configs/executor.json \
  --predictions runs/selector/predictions.jsonl \
  --output runs/mater
```

Add `--paper-batches` to the selector command on the original ordered evaluation
manifest to reproduce the paper's input batches on one GPU. The benchmark runner
writes scene decisions and final reports to `runs/mater/predictions.jsonl` and
saves the per-scene execution records. Add `--dry-run` to the second command to
check the input bindings without model calls.

Under a shared standing mission, the selector scores six Yes/No decisions in one forward pass. It selects assessments with a Yes probability above 0.5. An empty selection ends the episode.

Each execution episode allows up to 8 tool attempts and 9 generations of up to 2,048 new tokens each. The final generation is reserved for reporting.

## Evaluation

Aggregate scores from the scene references, predictions, and matching report
reviews. For archived review ledgers, see the [scoring input guide](docs/REPRODUCIBILITY.md#scoring-inputs).

```bash
python scripts/evaluate.py \
  --references /path/to/evaluation/references.jsonl \
  --predictions runs/mater/predictions.jsonl \
  --reviews /path/to/evaluation/reviews.jsonl \
  --expected-scenes 500 \
  --output runs/scores.json
```

- **Assessment triggering** uses Micro-F1, Macro-F1, recall, and the false-positive rate (FPR).
- **Knowledge sufficiency (KS)** measures whether a warranted assessment retrieved sufficient evidence.
- **Final** averages evidence-supported answers over all evaluation scenes, including credit for correctly stopping on scenes with no warranted assessments. **Evidence-limited handling (ELH)** also accepts supported partial findings or justified uncertainty under the benchmark's evidence-limit criteria.
- **Strict supported completion (SC)** requires selection, sufficient evidence, and a supported answer for a warranted assessment. Macro-SC averages completion rates across the six assessment types.

For new predictions, prepare the [review jobs](docs/REPRODUCIBILITY.md#blind-review-jobs) and set the [judge configuration](configs/models/judge.example.json). See the [metric definitions](docs/REPRODUCIBILITY.md#evaluation-metrics) for aggregation details.

## Training

The task selector uses six binary initiation labels per training scene. The assessment executor uses supervised fine-tuning on tool calls and final reports. The [training guide](docs/REPRODUCIBILITY.md#training) describes the prepared inputs, configurations, and training commands for both components.

## Repository structure

```text
mida/
├── agent/          Task selector, assessment executor, and inference
├── tools/          MCP backend and geospatial evidence
├── evaluation/     Report review and scoring
└── training/       Selector and executor training
scripts/            Data validation, benchmark execution, and metric aggregation
configs/            Data, model, runtime, and training settings
prompts/            Standing mission, tool schemas, and review rubrics
docs/               Reproduction guide
assets/             Animated teaser, benchmark figures, dataset examples, and title badge
tests/              Regression tests
```

## Citation

```bibtex
@misc{he2026queriesmissionslearningassess,
  title = {From Queries to Missions: Learning When and What to Assess in Disaster Agents},
  author = {Jianlong He and Chuanming Zhu and Liang Liao and Jing Xiao and Yue Zhou and Chaofeng Chen},
  year = {2026},
  eprint = {2612.46636},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.46636}
}
```
