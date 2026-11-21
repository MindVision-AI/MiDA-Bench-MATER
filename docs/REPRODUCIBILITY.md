# Reproducing MATER

## Environment and external model dependencies

The Selector uses `internlm/Intern-Decision-4B`. The Executor uses
`Qwen/Qwen3.5-4B`. The training configurations in `configs/training/`
specify the model revisions. Download the matching model snapshots and set
their local paths in the model configuration. Set `upstream` to the matching
Intern-Decision checkout that provides `src.inference.engine.DecisionEngine`.
For the Selector checkpoint, use `hf download` with the pinned revision and
`--local-dir` so the files retain their Hugging Face revision metadata.

In the example configurations under `configs/models/`, set the local
checkpoint and adapter paths. Use the Selector's `adapter.pt` from epoch 4
and the Executor's `language_lora.safetensors` from epoch 2 to reproduce the
paper setup. Set `origin_lock` to the `MODEL_ORIGIN_LOCK.json` file for the
Qwen checkpoint. The Executor uses a 16,384-token context window.

The `models` and `tools` extras in `pyproject.toml` pin the model and MCP runtime versions.
Executor training checks the CUDA 12.8 build of PyTorch (`2.8.0+cu128`).
Geospatial library versions are unpinned; record the installed versions for
each execution environment.

The report-review model configuration is in `configs/models/judge.example.json`.

## External data and evaluation interfaces

### Data layout

Training and evaluation use external data and checkpoints. The data bundle includes
labels, demonstrations, imagery, candidate masks, GIS assets, cached evidence,
and prepared tensors. The dataset download link is pending.

### Evaluation manifest

The paper describes the source-specific split for the 500-scene evaluation roster.
The runner reads scenes in the order specified by the evaluation manifest.

Use `configs/data.example.json` to set the data root, scene list, scene
count, and asset entries for the prepared bundle. Scene and asset paths are
relative to `data_root`, which is relative to the manifest directory.
Update the image registry and runtime configuration to point to local files.

Each row in the episodes JSONL has the following fields.

| Field | Meaning |
|---|---|
| `case_id` | Stable scene identity, identical across all bound inputs |
| `selector_input` | Path to the Intern-Decision selector input |
| `executor_template` | Path to the assessment executor input template before the selected tasks are supplied |
| `runtime_config` | Path to the scene's tool-backend configuration |

Use the roster settings supplied with the evaluation data bundle.
Keep the case IDs in the order given by that roster.

The executor template includes the interface identifier, English
system guide, shared mission, complete 14-tool catalog, observation references,
and pending task activation. Reference labels and teacher records are stored
separately from model-facing inputs. The task selector supplies all six `yes`/`no`
strings and the matching ordered task list.

The image registry maps each episode's `image_ref` values to local image files.
List images in observation order, assign their phases, and supply each scene's
runtime assets.

### Inference order and evidence references

For paper Selector reproduction, use `--paper-batches` with the original
ordered evaluation manifest. The Selector assigns scenes to three logical
partitions in round-robin order, sorts each by descending processed sequence
length and ascending input ID, and reads batches of up to eight. One GPU runs
the partitions sequentially. `BATCH_PLAN.json` records the batch groups.
The default Selector entry point processes one scene per batch.

The benchmark runner executes scenes in manifest order with one active
episode at a time. Tool responses use stable evidence identifiers based on the
scene, call, and receipt order. Follow-up tool calls resolve these identifiers
to the actual receipts for the running session. The runtime's
`EVIDENCE_REFERENCE_MAP.jsonl` records that mapping alongside the exact
model-facing messages in the rollout. Evidence identifiers in the original
paper traces were session-specific. Evaluate new reports against reviews
bound to their exact text.

### Scoring inputs

`references.jsonl`: one row per scene with `case_id` and `labels`, exactly six
expert-verified binary initiation labels. A positive label means that the observations warrant investigating that assessment. Optional `known_positive_tasks` must agree with the labels.

`predictions.jsonl`: one row per scene with `case_id`, `gate`, `status`,
`B_entered`, and `Final`. The scorer requires one prediction per reference
scene. A correct stop has status `gate_empty_no_B`, a valid empty task list,
`B_entered: false`, and an absent Final.

`reviews.jsonl`: one row for **every reference-positive task**, including tasks
not selected and tasks without a Final. Use the ledger produced by
`mida.evaluation.reviewer`. It records the case and task, report availability,
content review, accepted handling, and evidence sufficiency. Represent a missing
report as `null` in predictions and as empty text in review jobs.

### Blind review jobs

Each job contains outer `case_id`, `task`, and an `input` object with exactly:

- `task`: the reference-positive task being evaluated;
- `Final`: full actual report text, or an empty string for no report;
- `S`: task evidence sufficiency from the prepared benchmark records;
- `environment_limited`: eligibility for evidence-limited handling;
- `primary`: primary tool evidence returned for the task;
- `temporal`: temporal-product evidence, or an empty list;
- `flags`: extraction and navigation diagnostics;
- `environment_state`: evidence-scope identifier.

The judge receives the `input` object and cites exact quotes from Final.
Spatial tasks also require a task-specific location in the report itself.
Typed temporal-water tasks are assessed on dates, area, change, and trend.

## Training

Training uses the prepared data bundles and the model checkpoints above.

| Setting | Task selector | Assessment executor |
|---|---|---|
| Prepared training count | 1,359 scenes | 1,099 teacher trajectories |
| Epochs / optimizer updates | 4 / 228 | 2 / 246 |
| GPUs / per-GPU batch | 3 / 8 | 3 / 3 |
| Global batch | 24 | 9 |
| Learning rate | 5e-5 | 1e-4 |
| LoRA rank / alpha | 8 / 16 | 16 / 32 |
| Seed | 20261014 | 137 |
| Selected checkpoint | Last update, epoch 4 | Last update, epoch 2 |
| Objective | Masked decision-position supervision | Assistant-token-normalized SFT |

The selector and executor are trained separately with language-branch LoRA.
The pretrained backbone and visual parameters are frozen in both stages.
Selector supervision combines full-vocabulary and binary Yes/No cross-entropy
at each decision position, with weights for assessment type and class.
Executor SFT uses 1,099 replayable demonstrations. During training, the
demonstration supplies the assessment set and the loss applies to assistant
tool calls and report text. At inference, the executor receives the selector's
predicted assessment set. See `configs/training/` for the training settings.

### Training the task selector

The directory supplied as `--output` must already contain `protocol.json`,
`source_lock.json`, `input_lock.json`, `train_requests.jsonl`, `train_gold.jsonl`,
and `image_registry.jsonl` from the prepared training bundle.
`configs/training/selector.json` summarizes the settings. The prepared directory
supplies the full protocol.

```bash
python -m mida.training.selector preflight \
  --output /external/train/selector --upstream /external/Intern-Decision \
  --checkpoint /external/models/Intern-Decision-4B
python -m mida.training.selector capacity \
  --output /external/train/selector --upstream /external/Intern-Decision \
  --checkpoint /external/models/Intern-Decision-4B
torchrun --standalone --nproc_per_node=3 --module mida.training.selector train \
  --output /external/train/selector --upstream /external/Intern-Decision \
  --checkpoint /external/models/Intern-Decision-4B
python -m mida.training.selector validate_completion \
  --output /external/train/selector --upstream /external/Intern-Decision \
  --checkpoint /external/models/Intern-Decision-4B
```

Keep the upstream commit and model revision pinned in the model settings.

### Training the assessment executor

The Executor uses the prepared manifest, corpus, and encoded tensors for
the 1,099 demonstrations. Set the local model and dataset paths in the prepared
configuration. Training presents each full sequence once per epoch, including
in the final batches.

The module provides `verify` for a manifest preflight and `train` for training.
Launch `train` with `torchrun --standalone --nproc_per_node=3` and a fresh
output directory. See the module's command-line arguments with

```bash
python -m mida.training.executor --help
```

The prepared training bundles will be distributed with the dataset.

## Tools and evidence

The 14-function catalog is listed in `prompts/tool_catalog.json`. Every scene
uses the same tool schemas and descriptions.

| Interface | Purpose |
|---|---|
| `measure.task_assessment` | Task-bound candidate extent and location measurements |
| `gis.model_candidate_intersection` | Candidate spatial overlap |
| `gis.prediction_population` | Population proxy overlay |
| `gis.model_candidate_native_terrain_relation` | Native terrain relationships |
| `gis.predicted_region_historical_context` | Historical mapped context |
| `mission.read_evidence` | Available mission evidence |
| `planning.inspection_capacity` | Resource-bounded inspection planning |
| `planning.road_service_context` | Road/service evidence context |
| `planning.medical_access_candidates` | Evidence-bounded medical-access candidates |
| `evidence.delivered_reports` | Delivered report evidence |
| `analysis.impact_evolution` | Temporal impact analysis |
| `vis.impact_timeline` | Temporal impact summary |
| `evidence.read_detail` | Additional evidence detail |
| `analysis.surface_water_evolution` | Multi-date observed surface water |

The controller launches the stdio MCP server with the scene's runtime
configuration, which identifies its predictions, GIS data, and evidence.

Tool results retain their observation and evidence scope: road overlap describes
exposure, surface-water measurements describe observed water, and landslide
extent and paired change are separate assessments. Asset availability is
scene-specific. Tool failures are recorded as execution errors. The controller
provides generic schemas, format feedback and a Final-only instruction on the
last generation.

## Evaluation metrics

MiDA-Bench evaluates assessment triggering, evidence acquisition and assessment
completion. The evaluation split contains 500 scenes. Of these, 312 warrant at
least one assessment and 188 warrant none. Across six assessment types, this
gives 479 positive and 2,521 negative scene–assessment pairs. JSON scores are
fractions. Multiply by 100 to obtain the percentages used in the paper.

### Assessment triggering

Micro-F1 pools all 3,000 initiation decisions. Macro-F1 averages the six
per-assessment F1 scores. Recall measures the fraction of warranted assessments
selected. The false-positive rate (FPR) is FP / (FP + TN) over the 2,521
negative pairs. The scorer also records precision, accuracy and output validity.

### Evidence acquisition

Knowledge sufficiency (KS) is the fraction of the 479 warranted assessments
for which the agent retrieves sufficient evidence at the required scope.
Missed initiations and unsuccessful retrievals receive zero.

### Assessment completion

**Final.** For a scene with warranted assessments, the scene score is the
fraction of those assessments with an evidence-supported core answer in the
report. For a scene with no warranted assessments, a correct stop receives one.
Final averages these scores equally across all 500 scenes.

**Evidence-limited handling (ELH).** ELH uses the same scene weights and stopping
rule as Final. In addition to a supported full finding, it accepts a supported
partial finding or justified uncertainty when the predefined evidence limits
apply.

**Strict supported completion (SC).** A warranted assessment counts as complete
when it is selected, sufficient evidence is retrieved and the final report
provides a supported answer. SC (SC-μ) pools all 479 warranted assessments.
SC-M averages the completion rates of the six assessment types.

### Reusing review results

Use the archived review ledger and matching predictions to reproduce an existing
score.
