# V-JEPA 2 spill representation and architectural audit

**Date:** 4 December 2026. **Status:** research and documentation only; no
corrective implementation approved. **Audited checkout:**
`bcbd88858aa0da1bc04a4b1347db01637fcc2878` (clean before this audit).
No model forward, training, test suite, GPU job, dataset modification, or
checkpoint modification was performed for this audit. New calculations below
parse saved JSON/manifest records, rehash live video files and inspect MP4
stream headers, not new model outputs.

The [research status and ledger](RESEARCH_STATUS.md), [November evidence
analysis](EVIDENCE_ANALYSIS.md), [hypotheses](OPEN_QUESTIONS_AND_HYPOTHESES.md),
[literature review](LITERATURE_NOTES.md) and [validation roadmap](VALIDATION_ROADMAP.md)
remain the shared research record. This audit extends and, where explicitly
stated, qualifies the November review; it is not another training recipe.
The [scientific standards](SCIENTIFIC_STANDARDS.md) define evidence labels
and approval gates. **VERIFIED** here means source code or primary saved
artifact inspected in this audit; **REPORTED** means an earlier report;
**INFERRED** means a deduction from those observations; **HYPOTHESIS** needs
a discriminating experiment; **UNTESTED** is a proposed experiment;
**UNKNOWN** is missing evidence. Paths beginning `R/` in tables mean
`reports/experiments/` relative to the repository root.

## 1. Executive diagnosis

**The existing model has learned to recognize the supplied video labels
within strongly different acquisition populations. It has not demonstrated
spatially grounded identification of liquid.** A correct episode decision
and a correct liquid-region explanation are different measurements.

- **VERIFIED — representation bottleneck:** the selected final V-JEPA 2
  tubelet is averaged over all its spatial tokens before the causal adapter.
  No spatial index reaches any of the four authoritative losses.
- **VERIFIED/INFERRED — objective and data jointly underdetermine the cause:**
  the class labels and acquisition cohort are almost perfectly coupled.
  A representation of the room, sensor rendering, texture or activity
  can minimize the semantic term without encoding liquid location.
- **VERIFIED from historical evidence — freezing is not sufficient to explain
  failure:** Experiment 81 compared the frozen encoder against training all
  encoder blocks plus trajectory, under matched data and update budgets.
  Recognition stayed saturated and known spatial misses persisted.
- **VERIFIED from saved controls — final token position is not local
  material evidence:** unchanged pixels at a probe can yield different
  late tokens after distant context changes. Even contextual padding tokens
  classify the selection set. Content-only pooling did not repair the
  observed misses.
- **Attribution limitations are independently important.** The temporal
  attention plot does not measure spatial position. Early methods use a
  single prototype similarity or pooled patch direction, later methods use
  the trained decision margin. Explicit attention replay has finite-precision
  discrepancies; raw attention/rollout is not class relevance. Production
  input gradients and several removal controls also fail to establish
  liquid identity. There is no known-location positive control yet.
- **New VERIFIED evaluation limitation:** every one of the 76 additional
  byte-unique evaluation sources appeared by byte hash in an earlier
  156-source learning-rate study (section 3.2). They are excluded from
  the current checkpoint's 80-source study, not historically untouched.
- **New VERIFIED design incompatibility:** the current group splitter
  rejects any group containing both classes. A matched dry/spill scene
  group necessarily contains both; its split design will need a different
  grouping contract before the proposed future study.

These facts do not establish that the encoder contains *no* liquid
information, that the trained classifier uses exclusively background,
or that all explanations miss. They support a priority: **validate the
measurement and break the acquisition/label coupling before more global
optimization.** Keep the original four-loss pipeline as a recognition and
representation-trajectory baseline.

## 2. Synchronization with the Claude Code research history

### 2.1 Sources and scope

Reviewed the versioned November 10 research documents, `CLAUDE.md`,
`.claude/agents/` role descriptions, the project-scoped Claude session history
under `~/.claude/projects/-home-olemou-video-RepLearning/`, and saved
experiment reports/artifacts. The relevant research session is
`4f74ed27-1feb-4fbe-9a46-466cfc5d330a`. Its audit handbacks cover early
trajectory runs, patch/mirror/final-attention experiments, dense and
annotation-free branches, code and documentation, literature verification,
skeptical review, numerical fact check and dataset provenance. One literature
attempt has no finished handback; the finished review and its limitations
are recorded in [LITERATURE_NOTES.md](LITERATURE_NOTES.md). The other available
project session concerns GitLab tooling, not spill research. Research
preferences and the approval gate in the project-scoped memory agree with
the current request. Raw transcripts are not copied into project config;
agent outputs are historical evidence, not fresh approvals.

| Claude audit area | Canonical record retained | December disposition |
|---|---|---|
| Earlier experiment results and budgets | [Research status](RESEARCH_STATUS.md), L01–L22 | Retain numerical/protocol distinctions; check key primary artifacts below |
| Two scientific interpretations and skeptical review | [Hypotheses](OPEN_QUESTIONS_AND_HYPOTHESES.md), [Evidence analysis](EVIDENCE_ANALYSIS.md) | Keep rivals and unresolved disagreements; refine identification claims |
| Dataset leakage, camera-pair hypothesis, label provenance | Research status §3 and evidence analysis §4 | Add historical hash-level exposure check; do not promote candidate pairs to verified event IDs |
| Literature review and fact-checking | [Literature notes](LITERATURE_NOTES.md) §7 | Preserve full-text/abstract/code-only distinctions; add primary V-JEPA review here |
| Prior implementation inconsistencies | Evidence analysis §7 | Re-audit current code in §§5–9 |
| Proposed protocols and skeptical conditions | [Validation roadmap](VALIDATION_ROADMAP.md) | Refine gates in §11; all new model work remains UNTESTED |
| Research agents, approval, controlled execution | [Agent workflow](AGENT_WORKFLOW.md), [Scientific standards](SCIENTIFIC_STANDARDS.md) | Shared entry point in AGENTS; preserve Claude roles without separate scientific truth |

The existing ledger and this audit cover the trajectory smoke, 20-source and
156/80-source batch searches, 100-update trajectory reports, all-patch ViCo
and retention variants, final-attention and mirror variants, the two test_80
galleries, FG/BG software-only implementation, automatic/normal-reference
and dense/local thermal attempts, scene-confounding audit, Experiment 81
proposal/execution/all-block diagnostics, normalized attention, relative clock,
and latest context-locality controls. The balanced dataset and preflight
reports are data/protocol checks, not localization successes. Existing
experiment directories are preserved. Previous Claude fact-check corrections
(e.g. the legacy nine-file set is not a verified dry/spill paired collection)
take precedence over earlier draft interpretations.

### 2.2 Claims that remain separate

| Claim | Current verdict |
|---|---|
| C1. Fitted-source class separation | Established |
| C2. Recognition on additional files within the acquisition distribution | Established for the evaluated files; scene/event and historical independence are not established |
| C3. Reliance on liquid rather than confounding information | Not established |
| C4. Attribution concentrated on visible liquid | Known qualitative failures; full-population miss rate unknown; instrument validation incomplete |
| C5. Spatial localization | Not measured against independent liquid-region reference |
| C6. Unseen-scene generalization | Not established |
| Separate temporal claim | Prediction of pooled representation targets below persistence is established; physical liquid dynamics are not |

This is a claim about evidence, not the impossibility of learning from
weak labels. A valid within-recording counterfactual may test C3 even with
between-source confounding. The present controls lack a verified
liquid-specific intervention/reference.

## 3. Data construction, leakage, shortcut availability

### 3.1 Current corpus and split identity

**VERIFIED:** the live manifest at `/home/olemou/videos/manifest.jsonl` has
SHA-256 `c615d32dcc233ec74560041b4e9278a681caea48dfff94b648526a8cb9b2f982`,
equal to the saved November inventory. It has 173 records and 173 distinct
`source_sequence` strings. Those strings are not camera/room/event IDs.
All 173 recorded FPS values are 15. The saved byte audit
[R/spill_context_locality_20261106/dataset/results.json](../../reports/experiments/spill_context_locality_20261106/dataset/results.json)
contains 156 unique byte hashes, 78 clean and 78 cold, with 17 redundant
clean entries across 13 duplicate groups. No cross-class byte duplicates.
**Additional live dataset audit (requested during this review):** read the
bytes of all 173 MP4s under `/home/olemou/videos`. All files exist, every
SHA-256 equals the corresponding saved November `source_rows` value,
there are no unlisted MP4s, and the live deduplication independently
reproduces the 156 unique hashes, 13 duplicate groups and no cross-class
duplicate groups. Read stream headers with FFprobe (no model inference,
no full-frame decoding): all 173 report frame count, width, height and
average frame rate matching their manifest record. All 173 are H.264
High-profile `yuv420p` (8-bit decoded representation); no explicit
color-range or color-space fields are supplied in those headers. This
does not recover the original thermal-sensor bit depth, physical
temperature calibration or camera settings. Only clean/cold MP4s,
the manifest and conversion-error log are present; no scene/camera
sidecars, masks or raw radiometric files were found in this directory.
The conversion log records an unreadable source image for cold
folderImage80 and a missing/empty intermediate video for clean
videoframe200, not extra usable labeled videos. No file was changed.
Header parity is not a runtime TorchCodec/FFmpeg pixel parity test.

| Label | Manifest records | Byte-unique sources | Native shape after deduplication |
|---|---:|---:|---|
| clean | 95 | 78 | 77 at 384×288; one at 640×480 |
| cold | 78 | 78 | 78 at 640×480 |
| warm | 0 | 0 | Not represented |

The 80-source study contains 40 clean and 40 cold, 64 training and 16
repeatedly used selection sources. The user confirmed in the November 10
research discussion that dry and spill classes do not share scenes (REPORTED
researcher statement in the ledger §3.1). The labels are filename-derived
(`data/conversion.py:discover_flat_sequences` / flat sequence discovery,
`data/labels.py`): `no_spill_` → clean, `spill_` → spill; a mixed-label
folder is rejected. The scene/session, capture time, sensor model, raw
temperature scale, gain/automatic leveling and dry/spill capture status are
not in this manifest. The recorded 15 fps is a playback/conversion convention;
physical capture rate is UNKNOWN. Do not infer spreading velocity from it.

The sole clean file at 640×480, `clean_folderImage81`, is described in the
November audit as pooled frames with scene changes, not a continuous dry
recording of the cold setup. Its manifest label is not independently verified.
Its conflicting model/clock/window decisions cannot stand in for a matched
dry scene. Earlier `dataset/liquid_test/` material has uncertain provenance
and mixed historical category assignments, and is not a verified new test set.

**Historical candidate-pair audit — superseded by owner confirmation**: see
[the December execution follow-up](SPILL_GROUNDING_FOLLOWUP_20261204.md)
for actual39 consecutive pair event provenance, five original train/selection
overlaps and the new grouped control. Before that confirmation, the November metadata audit
found 37 disjoint adjacent-ID cold pairs within 15 recorded frames of each
other in duration, including 3 train/selection pairs. Under that proposed
pairing, 8/8 cold selection files have a partner outside selection, and 21/38
additional cold files have a partner inside the 80-source study. Read
[the ledger §3.1](RESEARCH_STATUS.md#31-findings-of-the-read-only-dataset-audit-10-november-2026)
for exact pairs and counts. This is a candidate grouping, possibly
simultaneous cameras; equal duration is not proof. Use conservative grouping
in sensitivity analysis, not invented scene ground truth. The remaining
17 additional cold IDs are only *without a presumed adjacent partner*, not
certified unseen events.

### 3.2 New historical-exposure audit (read-only cross-reference)

**VERIFIED:** joined the 76-source November evaluation by both ID and
SHA-256 against the 21 October 156-source tuning study. Sources:

1. [Earlier tuning report](../../reports/experiments/trajectory_lr_search_real12_20261021/tuning_v5/report.json):
   `train_source_ids`, `validation_source_ids` (124/32 respectively).
2. [Earlier balanced-corpus provenance](../../reports/experiments/balanced_78_clean_78_spill_20261021/provenance.json):
   `selected_video_sha256`, which contains 156 unique hashes. Its
   `source_manifest_sha256` equals the current live manifest hash.
3. [November additional-source evaluation](../../reports/experiments/spill_context_locality_20261106/source_excluded/results.json):
   `sources[].video_id`, `sources[].sha256`. The saved earlier balanced
   manifest hash is also consistent with its provenance.

| Role in the earlier 156-source LR search | Exact ID overlap with the 76 | Byte-hash overlap |
|---|---:|---:|
| Training | 54 | 54 |
| Selection | 20 | 22 |
| Not represented | 2 | 0 |

The two ID-only misses are `clean_videoFrame56` and `clean_videoFrame58`,
byte-identical respectively to earlier selection IDs `clean_videoFrame123`
and `clean_videoFrame135`, confirmed by the saved duplicate groups and
older selected hashes. All 156 current unique hashes occur in the original
156-source study provenance. This upgrades the earlier uncertainty about
historical file-level exposure to **confirmed previous research exposure**.
It does not mean that a particular Experiment 81 optimizer saw the 76
excluded sources, that its checkpoint inherited learned weights from
those trials, or that the numerical 76-source results are invalid.
It means there is no pristine final file-level test in the current corpus
relative to the project research history. Preserve the term
"source-excluded from current study", not "independent test".
Selection by scene/event and new acquisition are still needed.

### 3.3 Confounders and causality

| Candidate shortcut | Available evidence | What remains unestablished |
|---|---|---|
| Global intensity | Mean brightness alone separates 64/64 train and 16/16 selection in the [scene-confounding audit](../../reports/experiments/spill_scene_confound_audit_20261022/report.md) (REPORTED) | Exclusive use by the trained network: actual mean-only and mean-matched controls do not support that simple account |
| Floor texture, view geometry and room | Coarse layout/rank-normalized layout separates selection (same report); repeated rooms/views (Claude contact-sheet review, REPORTED) | Which structures cause the margin; spatially compact nuisance cues are possible |
| Acquisition, scale, compression, rendering | Verified near-coupled native resolution; distinct export cohorts; bitrate/file size correlate in earlier metadata audit | Model input is resized RGB, not filenames or container metadata. A one-direction resize test did not identify native size alone as the cause |
| Actor and action | People in 33/40 clean and 40/40 cold as viewed by Claude (REPORTED). Some wrong peaks lie on people | Pouring/action vs liquid distinction; mere person presence is not sufficient to separate all sources |
| Absolute clock, clip duration, context length | Clock shifts reverse some decisions; elapsed adaptation fixes origin invariance in tested cases (L20–L21). Constant input yields changing prefix features (L22) | Physical motion learning; clock correction did not establish liquid focus |
| Duplicates or correlated events | Byte duplicates handled for current split; historical exposure confirmed above; two-view hypothesis unresolved | Scene/event independence and re-encoded/overlapping video detection |

**INFERRED identifiability problem:** let Y denote the episode label, A
acquisition/scene, and R actual liquid region. On the available support,
Y is almost recoverable from A. Training against Y cannot distinguish an
embedding encoding A from an embedding encoding R when both predict Y.
Class balancing and hard-negative mining regulate class geometry, not the
missing within-scene dry/spill comparison. Strong augmentation might remove
individual shortcut cues, but cannot create the missing factual contrast
and could destroy a weak liquid signature. The root cause is not established
as one particular nuisance; a mixed strategy is plausible. The user does
not want manual points, MIL or a decoder; none is introduced here.

### 3.4 New sampling-support audit on the live corpus

**VERIFIED metadata arithmetic, not feature extraction:** applied the
centered sampling formula from `TemporalSampler.sample_with_validity`
(`offset_i=i*15/4`, start=max(0, (n-1-offset_last)/2), nearest-integer
indices, count only in-range positions, floor pairs) to the live-matching
manifest/byte inventory and the original 80-source split IDs. This
reconstructs the requested sample schedule at recorded 15 fps;
it does not measure actual physical time. Span fraction is the inclusive
first-to-last complete-tubelet source-frame span divided by file frame
count, **not** the proportion of frames passed into the encoder.

| Cohort / subset | Files | 12-frame complete | 12-frame median start (playback s) | Median span/file fraction | 64-frame complete, hypothetical |
|---|---:|---:|---:|---:|---:|
| All unique clean | 78 | 78 | 9.00 | 14.0% | 42 |
| All unique cold | 78 | 78 | 17.73 | 7.4% | 75 |
| Study clean | 40 | 40 | 6.43 | 17.9% | 20 |
| Study cold | 40 | 40 | 18.63 | 7.1% | 38 |

The actual 80-source study therefore does not have a valid-tubelet-count
imbalance: all 80 have six observed tubelets. Absolute start time is
nevertheless predictive of acquisition/duration. Most of each recording
is outside the selected span, especially cold recordings. These
metadata calculations do not establish missing the visible spill
in that span (the known examples contain visible liquid).
The standard *hypothetical* 64-frame default would have valid lengths
down to 10 tubelets for study clean and 28 for study cold, and only
20/40 vs 38/40 complete clips. Even with correct padding masks, the
number of real observations can itself be a shortcut. Before a longer
window ablation, match real context support and evaluate clock/length
controls; do not label repeated tail frames observed or silently
change the historical 12-frame protocol. No new encoder inference
was performed for either length here.

## 4. Original V-JEPA 2: paper versus implementation

### 4.1 Primary-source review

Opened [Assran et al., V-JEPA 2 (2025), original paper v1](https://arxiv.org/html/2506.09985v1),
especially §2.1 and Eq. 1, §2.4, §3.1, §5 and appendices B.3, C.1/C.2.
Inspected the official repository's
[encoder](https://github.com/facebookresearch/vjepa2/blob/main/src/models/vision_transformer.py),
[predictor](https://github.com/facebookresearch/vjepa2/blob/main/src/models/predictor.py),
[attention modules](https://github.com/facebookresearch/vjepa2/blob/main/src/models/utils/modules.py),
[mask generator](https://github.com/facebookresearch/vjepa2/blob/main/src/masks/multiseq_multiblock3d.py),
[pretraining loop](https://github.com/facebookresearch/vjepa2/blob/main/app/vjepa/train.py),
and [hub backbone builders](https://github.com/facebookresearch/vjepa2/blob/main/src/hub/backbones.py).
These links describe the inspected upstream source, not a claimed historical
upstream commit used in October. The local HF configuration and parity
artifact identify the actual project encoder, not a new upstream execution.

Original pretraining predicts withheld *latent patch features* given visible
context tokens and position-indexed learned mask tokens; the target encoder
is an EMA teacher, stopped in the loss. Its mask is not a spill mask.
The base encoder is bidirectional over available spatiotemporal tokens,
not an autoregressive causal Transformer. The separately trained V-JEPA 2-AC
predictor conditions future patch predictions on actions/states and uses
block-causal attention on patch grids from independently encoded frames.
It is a distinct model; the pooled-prefix future-delta model here is not
its action-conditioned predictor. The paper's downstream
classification probes attend to frozen token features; late multi-layer
probes on some tasks use blocks 17,19,21,23 (ViT-L, zero-based). Its robot
rollout visualizations decode latent predictions (appendix B.3), not a
class-specific attention explanation. None supplies a validated LWIR spill
locator.

| Interface | Official action-free V-JEPA 2 | Current trajectory project |
|---|---|---|
| Encoder input | Visible token subset in pretraining; unmasked token grid for probes | Complete observed prefix, full-frame letterbox |
| Pretraining mask | Spatial/temporal blocks, gathered visible-token indices; original positions retained | No masked-latent pretraining step; temporal validity and prefix truncation |
| Target | EMA teacher token embeddings at withheld positions | Immutable pretrained spatial mean of future observed prefix |
| Predictor | Transformer with mask-token positions, predictions at patch positions | Newly initialized dynamics MLP plus time-delta MLP on pooled temporal states |
| Objective | Self-supervised masked latent L1 prediction | Episode-label ViCo, matched-view alignment, prediction and retention (Smooth L1 on pooled targets) |
| Downstream readout | Attentive probes over token grids, optional multi-layer | Uniform spatial mean, then causal temporal readout |
| Temporal causality | Base unmasked encoder not causal; AC predictor separately block-causal | Independent past-only observed prefixes plus causal adapter |
| Visual explanation | Probe performance/feature prediction visualizations; no official spill attribution protocol | Local raw-attention, gradient, rollout, perturbation implementations |

The project is a **supervised causal adaptation of the V-JEPA 2 encoder**,
not a reimplementation of the pretraining pipeline or action-conditioned
world model. Omitting the official predictor is a deliberate architecture
choice, not a missing tensor bug. It changes the scientific claim: current
prediction loss cannot certify spatial future prediction.

Related [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) targets dense feature
quality; its alternate encoder is already present in the repository. Its
abstract describes loss on both visible and masked positions and
intermediate-layer supervision. Its stronger grounding motivation does
not validate thermal material recognition.
Earlier dense-backbone trials did not solve this dataset (L15); another
backbone switch is not the first correction. Prior work on [weak localization
evaluation](https://arxiv.org/abs/2001.07437) and [scene-overfitting in video
anomaly evaluation](https://arxiv.org/abs/2505.19022) supports separating
recognition and spatial identity, not importing their annotated benchmark
protocols unchanged. [Scene-bias AUC audit](https://arxiv.org/abs/2608.11985)
provides external evidence that pooled ranking can hide recording-property
bias (abstract re-opened; the earlier Claude review and evidence depth
are preserved in LITERATURE_NOTES §7.3). Its benchmark is not LWIR.
The 2.1 and weak-localization/anomaly papers were checked at abstract
level here; no dense benchmark was reproduced.

### 4.2 Backbone compatibility and masking

**VERIFIED static review:** `models/checkpoint.py:VJEPA2Architecture`
and `models/encoder.py` define the actual custom ViT-L. The local
`/home/olemou/hf/config.json` documents 64 frames/checkpoint, 256 square
input, patch16, tubelet2, width1024, 24 blocks, 16 heads, GELU, MLP ratio4,
LN epsilon 1e-6, QKV bias, and predictor width384/depth12/heads12.
`load_pretrained_encoder()` loads HF's encoder through explicit Q/K/V
concatenation; it consumes every encoder key and uses strict state loading.
It returns a wrapper with new Gaussian heads, but causal extraction uses
only `.encoder`. **The official predictor is not imported into the
trajectory model.** The custom code has no class token.

Conv3d patch embedding has kernel and stride (2,16,16), giving temporal-major,
row-major spatial flattening. Each block is pre-LN, QKV self-attention,
residual, pre-LN MLP, residual. Each 64-channel head allocates 20 channels
per time/height/width RoPE axis, leaving four unrotated channels. The local
`_rotate` uses the upstream checkpoint's peculiar repeated-frequency layout.
The official `rotate_queries_or_keys` comments explicitly describe the
legacy frequency duplication issue and warn of checkpoint incompatibility
if corrected. Do **not** replace it with the conventional adjacent-pair
formula in V-JEPA 2. V-JEPA 2.1 has its own rotation implementation.

For unmasked complete prefixes, local SDPA uses all observed tokens.
The optional `temporal_valid_mask` is a valid-key mask replicated over
space; it does not drop target tokens as upstream pretraining does and is
not a local/causal mask. Invalid-query outputs may exist in the generic
encoder and must be excluded by downstream validity. The authoritative
prefix extractor only forwards complete real tubelets. There is no future
video context in those cached states; the encoder's within-prefix global
attention is correct for that contract. A tensor from a full-video encoder
cannot be relabeled as an earlier causal state.

**Historical test evidence, not a new parity run:** [encoder parity](../../reports/experiments/experiment_81_execution_20261106/encoder_reference_parity.json)
compared the custom encoder with installed HF on clean1/cold56, 2 and
12 frames, FP32 CUDA SDPA, identical normalized tensors: zero token and
last-tubelet pooled errors. This is strong narrow compatibility evidence;
it is not universal equivalence to every upstream configuration, masked
pretraining, BF16 backward, or V-JEPA 2.1 at a different grid.

## 5. Exact current pipeline and gradient audit

Code path references below use symbols rather than unstable hard-coded line
numbers. Entry points: [extract_causal_video_features.py](../../scripts/extract_causal_video_features.py),
[train_trajectory.py](../../scripts/train_trajectory.py),
[trajectory.py](../../src/vision_model/training/trajectory.py),
[vico.py](../../src/vision_model/training/vico.py). The split-aware October
study used `tune_trajectory_lr_batch.py`; the later matched Experiment 81
used `prepare_experiment81.py` and `train_experiment81.py`.

### 5.1 Tensor flow

Let B be clips/views in one forward, N sources, V view count, P observed
tubelets (six in the 12-frame study), S=16×16=256 spatial tokens,
D=1024, H=128 temporal latent width. The CLI extraction default is 64
frames; distinguish this from the actual 12-frame window of the recent study.

| Stage and symbol | Output shape / operation | Gradient and information |
|---|---|---|
| `VideoManifestDataset.__getitem__`, `TemporalSampler.sample_with_validity` | `[12,3,H_raw,W_raw]` uint8 with frame indices, validity | Decode/sampling outside training graph |
| `ThermalAugmentor`, `OfficialVJEPA2Transform` | `[12,3,256,256]` | Complete field of view, per-frame mean contrast, clipwise flip/gain; normalized input |
| `PatchEmbed3D` at prefix p | `[B,1024,p,16,16]` → `[B,256p,1024]` | Initially local tubelet receptive field, geometry known |
| `RoPEAttention` ×24 | Q,K,V `[B,16,256p,64]`; attention mathematically `[B,16,256p,256p]` | Global contextual mixing of all observed tokens; fused SDPA normally doesn't expose A |
| Final encoder norm | `[B,256p,1024]` | Token position remains, not local-only content |
| Prefix last-tubelet selection | `[B,256,1024]` | Earlier frames contribute through context, indices retained at this stage |
| **Spatial mean** | `[B,1024]` | **Spatial axis discarded.** Includes 192 content cells and 64 letterbox cells for 4:3 input |
| Prefix loop | `[N,V,6,1024]`, valid/timestamps `[N,6]` | Six separately encoded prefixes; cache detached; online student replay optional |
| `TrajectoryModel.down/clock` | `[2N,6,128]` | Layer-normalized input, learned linear scalar clock |
| `temporal` | two layers, four heads: `[2N,4,6,6]` attention, `[2N,6,128]` states | Upper triangle and invalid keys blocked; temporal axis only |
| `up` and residual | `[2N,6,1024]` | Zero-initialized residual projection; padded states zeroed |
| `event_score` | `[2N,6]` normalized over valid time | Learned scalar pooling weights, not encoder attention |
| Temporal pooling | `[2N,1024]` | Half valid-time mean + half event-weighted normalized state |
| `semantic` | 1024→64→128, `[2N,128]`, L2 normalized | Whole-episode class supervision |
| `dynamics` | `[2N,6,128]` | Matched-view state alignment and future delta conditioning |
| `future_delta` | selected `[valid_pairs,129]` → `[valid_pairs,1024]` | Adds predicted residual to normalized present state; no spatial positions |

At p=6, tokens=1536 and each explicit attention matrix has 16×1536²
entries per clip per layer; keeping 24 layers materially increases
diagnostic memory. Optimized attention is not a reason to fabricate an
attention tensor or differentiate an unused post-hoc copy.

### 5.2 Loss granularity and formal non-identification

For teacher or student tokens h[p,s], the observed feature is
`f[p] = S^{-1} sum_s h[p,s]`. The trajectory objective depends on f,
validity, timestamps, fixed teacher targets and labels. Let
`g[p]=dL/df[p]`. Then for a differentiable student extraction,
`dL/dh[p,s] = g[p]/S` at the final normalized consumed tubelet.
For any perturbations e[p,s] with zero spatial sum, the downstream
objective is unchanged if h is perturbed by e. This is a mathematical
property at the readout, not a claim that every such token perturbation
is realizable from input pixels or shared network weights. Earlier
attention projections, residuals and normalization can still yield
spatially varying input/parameter gradients.

Consequently a temporal attention layer cannot reconstruct a particular
spill region merely from increasing its capacity. The mean may preserve
some statistical evidence of liquid, but infinitely many spatial
arrangements share the same representation. Contextualization before
pooling means the same label direction can be present at positions that
do not contain liquid at all.

### 5.3 Four-loss contract

`L = L_ViCo(z_episode) + 0.1 L_align + 1.0 L_predict + 0.1 L_keep`

- Semantic: pairwise ViCo on episode embeddings (section 6).
- Alignment: Smooth L1 of the two views' dynamics at corresponding valid
  times. No spatial correspondence is trained.
- Prediction: horizons 1,2,4 tubelets. Add
  `future_delta([dynamics_t, timestamp_(t+k)-timestamp_t])`
  to normalized adapted state; regress toward normalized frozen future
  mean feature. Sum Smooth L1 over all valid scalar targets and divide
  by their global count. Persistence compares normalized frozen feature
  at t with its future target. The clock delta is from conversion indices,
  not independently calibrated physical time.
- Retention: Smooth L1 between normalized adapted state and detached
  normalized teacher feature. It preserves contextual representation,
  not local geometry or liquid.

**Gradient boundaries:** in frozen extraction `freeze_encoder(True)`,
`eval()`, BF16 weights on CUDA, `inference_mode()`, saved CPU cache.
The encoder is frozen by both requires_grad and the data boundary,
not merely omitted from AdamW. Cached training creates no encoder graph.
Calling a gradient method on the cached vector cannot generate a spatial
backbone gradient. `detach_teacher=False` is an opt-in differentiable
readout, not a change to frozen target semantics.

In Experiment 81, `OnlinePrefixEncoder` replaces the cached input
with student prefix means; FP32 master encoder, BF16 input/forward.
`collect_prefix_features` first collects values without a graph.
The detached leaf obtains the **global** loss cotangent, then
`replay_prefix_gradients` re-encodes each same prefix and contracts it
with the cotangent, propagating to the patch embedding, 24 blocks and norm.
The target teacher remains fixed. Recorded replay checks and parameter
change audits verify trainability for this run. It is an exact chain-rule
construction for the replayed forward, assuming the numerical path is
reproduced. The full arm did not change the spatial mean bottleneck.

`RelativeClockTrajectoryModel` subtracts the initial observed timestamp
inside the adapter, preserving the original future deltas. It is opt-in;
old absolute-clock checkpoints must not be interpreted as relative.

## 6. ViCo-LWIR versus the implemented objectives

Read [the supplied paper](../../loss_doc/VicoLWIR.pdf), §§III-B–E,
IV-A.1/A.2, equations 2,5–11 and Figure 7. The paper explicitly uses
patch-level ViT-B/16 representations, a 256-dimensional MLP projector and
backbone fine-tuning before freezing for the downstream classifier. It
uses image-level labels, not verified pixel supervision. Its controlled
data acquisition, confusing negative patterns, scene-level split and
separate OOD evaluation are material differences from this project.
The paper's qualitative final attention and rollout demonstrate examples,
not a quantitative guarantee that all attention peaks or extents are
liquid. The training data and patch/instance indexing details cannot be
recreated from a figure alone.

**VERIFIED implementation:** for normalized embeddings and unscaled
cosine c_ij, `vico.py` uses logits l_ij=c_ij/τ, τ=0.1, ε=1e-6:

```text
P_i = {j != i : y_j = y_i}
N_i = {k : y_k != y_i}
u_ij = 2/(exp(softmax_j(c_ij)) + exp(softmax_j(-c_ij)) + 2)
alpha_ik = sqrt(|N_i|) exp(l_ik)/(sum_{m in N_i} exp(l_im)+epsilon)
w_ij = 1                                    same original source
     = 1+tanh(progress*descending_rank_fraction(u_ij))  other positive
loss_ij = softplus(log(sum_{k in N_i} alpha_ik exp(l_ik)+epsilon)
                   - log(w_ij) - l_ij)
L_ViCo = mean_i mean_{j in P_i} loss_ij
```

Eq. 6 of the paper fixes same-original augmented positive weights at one;
different-original same-class positives have curriculum weights. The
project adapts original image to source video in the episode branch.
Eq. 7's square-root negative count is retained. The paper's pseudocode
is not fully consistent with its displayed equations (temperature notation
and negative count factor); local code explicitly chooses single temperature
division and Eq. 7. Mining statistics are detached, ties use average rank,
and loss uses float64. These are specified implementation decisions;
do not claim an exact reproduction of every pseudocode detail. There is
no positive-positive shared partition or SupCon entropy offset. Fixed
final **curriculum progress** means pair weights are still recomputed
from current similarities, not a frozen numerical pair-weight matrix.

The all-patch branch `training/patch_vico.py` is a separate implementation:
`PatchProjector` maps each contextual token to 256d; `patch_vico` streams
all pair competitions with source-balanced anchor weights and detached
mining. `train_patch_vico.py` schedules selected tubelet times and uses
original-image ID = source × max_prefix_count + prefix index, shared
by both views. Every content patch gets its source class. That realizes
the project-specific weak patch-association rule; the paper explicitly
uses patch-level representations but does not supply ground-truth
foreground/background membership. With inherited labels, even a single
class-constant feature per video can minimize the objective.
`local_feature_retention` preserves initial pointwise teacher features,
not a liquid map. Earlier [all-patch results](../../reports/experiments/all_patch_vico_80_sources_20261021/report.md)
and [dual-loss audit](../../reports/experiments/spill_attention_dual_loss_audit_20261021/report.md)
document spatial homogenization and strong opposing patch attraction /
retention gradients. Their target labels are not the four-loss baseline's
episode supervision.

**REPORTED with primary artifact cross-check:** in the full arm final
global training-gradient audit, weighted pooled-feature norms are
semantic 1.7009e-9, alignment 1.7575e-6, prediction 4.8436e-5,
retention 7.4828e-6
([final_gradient_audit.json](../../reports/experiments/experiment_81_execution_20261106/final_gradient_audit.json)).
The prediction norm is about 28,476 times the semantic norm at that
point. It is an end-of-run pooled-feature diagnostic, not a measurement
of total parameter updates throughout the run or proof of AdamW gradient
starvation. It helps explain why lower joint loss need not move spatial
class evidence. Reweighting a saturated global term without better
supervisory support is not a demonstrated correction.

## 7. Attribution and visualization audit

### 7.1 Quantities actually computed

Use the actual classifier decision target for decision-specific diagnostics:
S(x) = cosine(z(x), spill training prototype) - cosine(z(x), clean
training prototype). Detach prototypes; freeze model weights during
explanation, but enable the input/attention gradients in the replay.
A single prototype similarity, one feature component, future prediction
error, and S are distinct targets.

| Method / code | Tensor / reduction | Valid interpretation and limitations |
|---|---|---|
| `models/attention_maps.py:received_attention`, legacy `visualize_video_model.py` | Incoming A averaged over valid queries/heads; full clip | Class-independent attention mass. No gradient, not causal trajectory attribution |
| `temporal_attribution.py:capture_attention,attribute_trajectory` | Adapter A and dS/dA, `[layers,heads,T,T]`; causal masks, aggregate over query/head/layer | Sensitivity of temporal attention edges to selected scalar. Does not explain all residual/event-pooling paths, no pixel coordinate |
| `event_score` | Softmax over valid normalized states | Temporal pooling, not temporal self-attention nor pixel attention |
| `spatial_final_block.py:attribute_spatial_final_block`, `models/final_block_maps.py:replay_last_tubelet` | `[B,16,S,pS]` final-block query/key probabilities, positive dtarget/dA | Original October conditional frozen-block diagnostic. Other prefix hidden states fixed; not full encoder attribution |
| `training/final_attention.py:prefix_key_map` | Raw, positive gradient, or signed A·g after a trained suffix/projector | Different patch/readout model, different target. Must label checkpoint/model family |
| `interpretability/spatial_layers.py:capture_spatial_attention` | Explicit differentiable probabilities used by selected blocks in value product, mask propagated | Captured tensor is genuine computational ancestor; suffix/FP32 probability implementation must be compared to original forward |
| `interpretability/online_trajectory.py:explain_prefix_group` | All 24 blocks, all heads: ReLU(dS/dA) and signed gradients. Final block ReLU(A·g). Sum prefix contributions to key tubelets | Final-decision-conditioned attention sensitivity for instrumented forward. Not original LeGrad; loses sign in positive panels and does not propagate all residual/value paths |
| `training/online_trajectory.py:rollout_last_tubelet` | Uniform last-tubelet query, residual-adjusted average A products, no CLS | Token information-flow heuristic; class-agnostic |
| `interpretability/attention_competition.py` | Exact logit derivative A*(g - sum_key(A*g)) | Sensitivity to feasible softmax logit changes. Signed zero-sum within row; not a new learned attention, not mask |
| `prefix_input_gradients.py:prefix_input_gradient` | Production pixel VJP across all prefixes, accumulates relevant earlier-frame gradients | Input sensitivity of normalized pixels; magnitude not signed amount of spill and not calibrated probability |
| `trapezoid_attributions` | Integrated gradient path approximation | Needs baseline justification and completeness; historical cold56 completeness checks failed |
| `control_experiment81.py`, `occlude_experiment81.py`, input controls | Re-encode entire affected clip/prefix path; compare S before/after | Intervention sensitivity; equal-area random and multiple-fill controls required. Removal can disturb texture/context; does not certify removed cells are liquid |
| Patch similarity/PCA, normal reference and local detector | Token feature/readout or independent local measurements | Representation/novelty/detector output, not explanation of original trajectory score |

**Primary-source distinctions:** [LeGrad, §3.2](https://arxiv.org/html/2404.03214v2)
constructs layer-specific activation targets from intermediate representations
and averages positive probability gradients. The project's final-margin
variants are adaptations rather than that exact multi-layer method; no CLS
token should be invented for this encoder. [Abnar and Zuidema's attention
rollout](https://aclanthology.org/2020.acl-main.385/) approximates attention
flow through layers, not a learned spill probability. [Integrated
Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) stresses
input attribution and path completeness. [Adebayo et al.'s sanity
checks](https://papers.nips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)
motivate parameter/target randomization; passing these alone does not measure
spatial localization on liquid. These are third-party explanation tools,
not official V-JEPA 2 training or visualization components.

### 7.2 Technical correctness and failure modes

- **Verified causal indexing:** prefix p includes the first 2p sampled
  frames. Spatial key tubelet t comes from its two observed frames;
  later prefixes can attend to it. Legacy cache frame indices are end
  frames, and timestamps are end index divided by recorded FPS. New
  prepared cache stores both indices. `save_temporal_overlay_video`
  compares end indices and displays temporal scores in a strip below
  unchanged images. It does not project a temporal scalar into pixels.
  The spatial renderer places one tubelet field on both of its frames;
  this cannot resolve their separate contributions. Input VJP can.
- **Conditional attention vs real input:** differentiating a probability
  in a final block is legitimate only when the captured tensor actually
  participates in A·V on the explained forward. The code replaces the
  value product accordingly. Treating individual probabilities as
  independent ignores row normalization; the logit VJP accounts for it.
  Both omit information carried through other operations.
- **Nonuniform prefix exposure (new analytical concern):** a key in
  tubelet t belongs to P-t+1 prefixes (one-based). The raw and rollout
  accumulators sum per-prefix mass; early keys have more chances to
  receive mass. Head/query means and prefix sums are a defined diagnostic,
  not invariant per-input-frame causal relevance. In gradient replay,
  true summed derivatives include actual repeated use of input; simply
  dividing every gradient by exposure would change the estimand. For
  probability/rollout comparison report opportunity-normalized *separate*
  summaries, and compare against the true summed VJP. This has not been
  tested as an explanation for known misses.
- **Numerical validation:** historical explicit BF16 vs production SDPA
  replay is not exact (maximum feature errors about .452 frozen/.298 full,
  margin errors .00223/.00112, from Experiment 81 diagnosis). Own replay
  exactness and decision sign agreement are necessary but cannot certify
  gradients equal to production. Known-source production input gradients
  also miss liquid. Historical IG errors for cold56 exceed tolerance
  for the tested mean and blurred references; preserve that result.
  No evidence here of a universal wrong RoPE/index implementation.
- **Mask and normalization:** legacy single-video displays allow a clip
  maximum and temporal sum/max normalization; these make comparisons
  of magnitude across clips unreliable. Current comparative galleries
  use fixed training-only q99.5 scales across arms and show native-grid
  evidence before interpolation. `map_geometry.py` inverts the full
  letterbox before blending. Signed and unsigned quantities have distinct
  color conventions. Low blue is low displayed response, not guaranteed
  dry. Red saturation after clipping is not proof of liquid, and changing
  a colormap cannot change a decision.
- **Targets and class-specificity:** earlier `attribute_trajectory`
  semantic-similarity mode explains one prototype cosine, not spill-minus-
  clean. The October all-patch head also admits a shared per-cell class
  direction. The previously high map cosine after target reversal/projector
  reset (~.97, L09–L10) is a warning for those methods, not automatically
  a failure of every later diagnostic. A correct score and faithful
  explanation can still highlight a non-liquid cue.
- **Spatial resolution:** input content is 256×192; token grid for content
  is 16×12. A cell corresponds nominally to 24 native pixels square for
  384×288 and 40 for 640×480. Resize can dilute small streaks; global
  attention subsequently mixes their context. Wider grids/intermediate
  features may retain more structure, but the dense 384-grid experiment
  is a negative localization result, not a guarantee of irrecoverability.

### 7.3 Additional check of saved removal tables (no new interventions)

The November skeptical review asked if mean deletion advantage was due to
one or two sources. Recomputed per-source
`top.margin_drop - mean(random_k.margin_drop)`
from the saved [frozen](../../reports/experiments/experiment_81_execution_20261106/input_controls/frozen/results.json)
and [full](../../reports/experiments/experiment_81_execution_20261106/input_controls/full/results.json)
`sources[].perturbations` lists. Restrict to the eight cold selection
sources; exclude cold56 (training) and all clean sources. Count strictly
positive advantage and report mean and median; no inferential independence
assumption.

| Frozen/full | Fraction | Mean-fill: positive count, mean, median | Blur33: positive count, mean, median |
|---|---:|---|---|
| Frozen | 5% | 4/8, .00368, .00445 | 8/8, .03400, .02820 |
| Frozen | 10% | 7/8, .04113, .03090 | 8/8, .05863, .04753 |
| Frozen | 20% | 8/8, .15271, .14461 | 8/8, .10382, .10392 |
| Full | 5% | 7/8, .03186, .01780 | 7/8, .03411, .01833 |
| Full | 10% | 8/8, .18262, .18770 | 8/8, .09955, .03496 |
| Full | 20% | 8/8, .98155, .85952 | 6/8, .37918, .36348 |

The count is not a pointing score. At 10/20% mean fill, the advantage is
not confined to one or two sources. At 5% frozen mean fill it is weak;
full 20% blur has negative advantage for cold13 and cold36. This provides
modest evidence that the map ranks decision-sensitive regions, with
strong fill/area dependence, not that a compact liquid-specific cause
has been identified or made necessary. A nonuniform global/contextual
cue could also yield unequal removal effects. Retain individual raw
results and avoid treating the 8 sources as 8 independent scenes.
The all-40 cold visual acceptance denominator is still UNKNOWN:
no new subjective annotation or retrospective rubric scoring was performed.

## 8. Evidence from actual past training, saved figures and probes

### 8.1 Provenance and protocols

| Artifact family | What was trained / what it shows |
|---|---|
| [October base audit](../../reports/experiments/trajectory_80_sources_real_ddp_all_losses_20261021/research_diagnosis/report.md) | `training/trial_01_checkpoint.pt` SHA-256 `1cf1e249c7241d49e1f0b2b83f9836099a40c600fef1e6edbf1224060570b036`; batch32 and peak LR 5e-4, 100 updates, warmup/cosine, **no optimizer reset**. Neighboring `trajectory_80_sources_real_ddp_100updates_20261021` t-SNE checkpoint hash differs but parameter tensors were reported equal. t-SNE includes train64 and selection16 together. Historical exact code snapshot missing. |
| [Experiment 81 execution](../../reports/experiments/experiment_81_execution_20261106/report.md) | Shared 80-source split; 100 full-batch updates, two selected views/source; trajectory LR 1e-3, full encoder LR 1e-5, reset before21, seed239. Comparison uses new fixed-precision teacher. Training/selection labels kept separate. |
| Experiment 81 frozen | SHA-256 `be8ca0fe712e1cb6e1ce86246a7a6b9112817d4849fcbe78441df3ab282c4b5a` from `frozen/completed.json` and `spatial/frozen/completed.json`. |
| Experiment 81 full | SHA-256 `8131eac907583755e1f80c0c09f70a6ec00dbc6b155360b33f2c615d251a200b` from matching full records. All 24 blocks, patch embedding and norm updated; not just attention. |
| [All-block review](../../reports/experiments/experiment_81_execution_20261106/all_blocks_report.md) | Known examples, intermediate layer peaks can approach liquid but no reliable common layer or complete extent. Not a layer-selection benchmark. |
| [Relative clock study](../../reports/experiments/spill_relative_clock_80_20261106/report.md) | Opt-in elapsed-time frozen trajectory, matched teacher and global terms. Fixed origin invariance does not fix focus. |
| [Named loss and t-SNE figures](../../reports/experiments/spill_relative_clock_80_20261106/tsne_curves/README.md) | Frozen absolute/elapsed comparison, not full fine-tuning. Original loss figures, plots, numeric histories and attention galleries left intact. |

November Experiment 81 saved spatial completion records name the same arm
checkpoint hashes as training. The model ID, precision and code snapshots
are recorded in its preparation/training/spatial subdirectories. That
validates artifact identity within recorded provenance, not the equivalence
of every old image or an untargeted attention method.

### 8.2 Recognition and curves

**VERIFIED from frozen/full `history.json` last row, selection fields**
under the Experiment 81 execution directory. Losses below are raw unless
labeled total; weights are 1/.1/1/.1.

| Selection measure, update 100 | Frozen | Full |
|---|---:|---:|
| Total | .02760684 | .01574245 |
| Semantic | 2.33676e-7 | 2.15539e-8 |
| Alignment | .00130604 | .000197479 |
| Prediction | .02438707 | .01417862 |
| Retention | .03088938 | .01544064 |
| Persistence | .03907016 | .03907016 |
| Accuracy | 16/16 | 16/16 |

Both have 64/64 training accuracy and perfect selection class retrieval/AUC
as reported in the same history. Training total .02601068 vs .01242306;
training semantic 9.3396e-7 vs 4.9960e-8. These are not independent
scene-validation curves. Validation loss is computed within validation's
own pair population, at fixed curriculum progress, not the training
term optimized on that batch. The near-zero semantic loss is compatible
with excellent label recognition and no extra spatial constraints.
The temporal terms were still improving at the fixed budget. The training
and selection points in the saved t-SNE panels show class structure;
the original-space retrieval/accuracy confirm label recognition but not
material identity. Frozen untrained feature probes already classify 16/16
(L06/L08). No model was selected in this audit by visual t-SNE distance.

On the 76 source-excluded files the saved results are:
frozen absolute 76/76, full absolute 75/76, frozen elapsed 75/76;
AUROC 1.0 for all, retrieval mAP 1.0/.99098/.99098. These use training
prototypes, not a refit to the 76, but see the new historical exposure
finding in §3.2. No spatial metrics were measured. AUROC and thresholded
accuracy can differ without a contradiction.

### 8.3 Negative and positive controls already completed

| Evidence (historical report/primary artifact) | Scientific implication |
|---|---|
| [Original diagnosis](../../reports/experiments/trajectory_80_sources_real_ddp_all_losses_20261021/research_diagnosis/report.md): order/residual controls retain label recognition | Causal adapter/temporal order not needed for those recognition outcomes |
| [Mirror/spatial branch](../../reports/experiments/spatial_semantic_mirror_warmup_80_sources_20261021/report.md) and [all-patch](../../reports/experiments/all_patch_vico_80_sources_20261021/report.md) | Mirror agreement allows uniform maps; inherited labels can homogenize patches |
| [Final attention](../../reports/experiments/final_attention_80_sources_20261021/report.md) and [dual loss](../../reports/experiments/spill_attention_dual_loss_audit_20261021/report.md) | Trainability and correct gradient path do not fix contaminated patch supervision |
| [Annotation-free](../../reports/experiments/spill_annotation_free_80_20261021/report.md), [dense](../../reports/experiments/spill_dense_fix_80_20261022/report.md), [local](../../reports/experiments/spill_local_relative_80_20261022/report.md) | Clean-reference novelty and local darkness/contrast targets may select background/person and miss liquid; target support is not correctness |
| [FG/BG implementation](../../reports/experiments/spill_fg_bg_implementation_20261021/report.md) | Bridge connectivity verified historically; no verified points and no accepted localization fit. Dormant, outside current no-annotation scope |
| [Experiment 81 diagnosis](../../reports/experiments/experiment_81_execution_20261106/diagnosis.md) | Full-backbone fine-tuning cannot resolve lack of local supervision by itself under tested protocol |
| [Normalized attention](../../reports/experiments/spill_attention_competition_80_20261106/report.md) | Correct derivative through softmax differs from probability gradient; still misses, removal gain depends on fill |
| [Context locality](../../reports/experiments/spill_context_locality_20261106/report.md), `padding_readout/results.json` | Padding-only contextual means classify all 16 selection sources in both arms; not a padding-pixel classifier |
| Context locality `locality/results.json` | With 11/12 of raw frame modified, protected core pixels and embedding exactly unchanged, but final normalized tokens change substantially. E.g. full blur median relative L2 .9018; early block0 .0164. Not proof of absence of liquid cues |
| Context locality `content_only_attribution/results.json` | Content-only pooling still wrong on known cases; removing padding from mean does not undo global mixing |
| Context locality `constant_prefix/results.json` | Four inspected sources × both models, static input context-length variation can exceed real variation (ratios 1.07–2.10). Ratios not subtractable estimates of motion |
| [Software verification](../../reports/experiments/spill_context_locality_20261106/verification.json) | Historical 257 pass/4 skip; separate real H100 probes. No new tests for this documentation-only phase |

Known inspected failures cold56 (training), cold10/cold13 (selection)
are fixed qualitative diagnostics. They are not new labels, spatial masks,
or acceptable tuning sets. No blue-red appearance criterion by itself
is a valid acceptance test.

## 9. Comprehensive code-path inventory and issue register

### 9.1 Module families and scope

The following inventory is by mechanism/data flow, not a claim that every
legacy script has been executed or every line proven correct. Current
source and relevant prior code audits were inspected; actual recorded
behavior takes precedence over names in YAML/README.

| Family | Modules / entry points | Audit judgment |
|---|---|---|
| Backbone and checkpoints | `models/{encoder,checkpoint}.py`, `scripts/inspect_encoder.py`, `check_experiment81_encoder_parity.py` | Strict HF weight import and compatible RoPE; narrow parity established. No masked pretraining predictor implementation |
| Dense alternate | `models/dense_encoder.py`, `extract_dense_spill_features.py` | Separate 2.1 ViT-L EMA loader, image/video tokenizers, 384-grid option, final norm; uses dense tokens but retains global context. No proof of thermal feature identity |
| Data and source construction | `data/{conversion,validation,labels,video_dataset,sampling,transforms,config}.py`, `images_to_mp4.py`, `prepare_balanced_videos.py`, `validate_videos.py` | Binary mapping, byte deduplication, playback-time sampling, full-FOV transform. Scene/event provenance absent |
| Causal cache | `extract_causal_video_features.py`, `run_trajectory_pipeline.py`, `prepare_experiment81.py` | Separate prefix encodes; mean bottleneck; finite seeded bank; cache checks. Teacher precision differs between October and November |
| Authoritative train | `training/{trajectory,vico,lr_search,distributed}.py`, `train_trajectory.py`, `tune_trajectory_lr_batch.py` | Correctly scopes all-data optimization vs split-aware training when used as documented. No spatial objective; group split restriction below |
| Online/clock | `training/{online_trajectory,relative_clock}.py`, `train_experiment81.py` | Controlled opt-in, detached frozen teacher and gradient replay; recorded policy matters |
| Patch/mirror readouts | `training/{patch_vico,final_attention,spatial_semantic}.py`, `train_patch_vico.py`, `train_final_attention.py`, `train_spatial_semantic.py`, `cache_final_attention.py` | Spatial tokens preserved but inherited labels/uniform mirror solutions; not original four-loss trainer |
| Normal-reference branches | `training/{normal_patch_reference,normal_spatial_student,thermal_candidates}.py`, `benchmark_normal_spill.py`, `train_normal_spatial_student.py`, `prepare_thermal_candidates.py` | Novelty relative to training-clean domain and local temperature proxy; not verified normal-vs-liquid in same scene |
| Dense/local branches | `training/{dense_spill,local_thermal}.py`, `prepare_dense_candidates.py`, `train_dense_spill.py`, `prepare_local_thermal.py`, `prepare_local_pairs.py`, `train_local_thermal.py` | Separate local scores, objectives, receptive-field controls. Dense signed contributions describe own decision; local pair term depends on unverified candidate/ring support |
| Dormant point/decoder/MIL | `models/spill_localizer.py`, `training/spill_localization.py`, `data/spill_points.py`, annotation and `train_spill_*` entry points | Historical alternatives, **not approved** now. Do not redirect the new task to annotation preflight |
| Gaussian/legacy pooled baselines | `models/gaussian.py`, `SupervisedVideoEncoder`, `training/{loss,video_contrastive,trainer,optimizer,checkpoint}.py`, `train.py`, `train_video_representation.py`, YAMLs | Different heads, objectives and cache policy. Full-clip encoder is not causal-prefix teacher; legacy Gaussian/SupCon/margin objectives are not ViCo Eq.10 |
| Attribution/reports | `models/{attention_maps,final_block_maps}.py`, `interpretability/` (including spatial, temporal, input, geometry, context and normal controls), `attribute_*.py`, `visualize_*video*.py`, `control_*.py`, `audit_*.py`, report scripts | Distinct scalar and mechanism definitions in §7. Do not equate separate local model maps with original classifier spatial explanation |

### 9.2 Confirmed inconsistencies, defects and conditional risks

Severity is scientific impact on the next study, not an assertion of a
runtime crash. No change has been made to fix any item.

| ID | Finding and exact source | Status / scope | Proposed action after approval |
|---|---|---|---|
| I1 | `training/lr_search.py:source_split` groups by source_sequence then rejects groups with more than one label, splits classes separately | **Confirmed design incompatibility** for matched dry/spill scene grouping. Not a failure on the current singleton/pure-label source groups | Add a separate mixed-label scene/session/event group allocator, whole groups in one split, balance globally and audit identities/hashes, not row-wise random split |
| I2 | `train_trajectory.py` fits all cache sources and constructs prototypes from them; its report explicitly says no held-out test | **Scope mismatch if reused as split trainer**, not a bug as documented | Require explicit split-aware runner for evaluation; never pass all 80 and call 16 held out |
| I3 | `attribute_trajectory.py:_reference` and `visualize_trajectory_video.py:_reference` construct auto prototypes from adjacent `representations.pt` without filtering train IDs, using a fitted-source contract. The latter accepts LR-search checkpoints | **Conditional leakage/provenance gap** if a mixed-split representation file is supplied. Not evidence previous train-only files leaked. E81 loader uses explicit train indices | Validate checkpoint/representation/cache IDs, split membership and hashes, train-only prototypes; reject ambiguous format. Use fixed S margin when claiming actual decision |
| I4 | `data/video_dataset.py:__getitem__` TorchCodec branch checks frame count but not manifest FPS/width/height equivalence; `extract_causal_video_features.py` records timestamps using manifest FPS | **Static metadata validation gap**; FFmpeg path checks dimensions/FPS. Live 173 stream headers agree with manifest; runtime decoder parity untested | Compare both decoder paths, save decoded metadata and both indices, fail mismatches. Do not call converted times physical |
| I5 | `TemporalSampler` uses rounded offsets; repeat_last marks in-range positions valid, loop marks all valid. It can repeat a decoded frame if requested sampling FPS exceeds source FPS | **Conditional sampling limitation**; current 15→4 centered windows unaffected by this rate case | Causal contract restrict policies and strictly increasing observed indices; verify enough tubelets for all requested prediction horizons |
| I6 | `train_trajectory.py` curve description says fixed final-curriculum reference weights; `vico_pair_weights` recomputes ranks and negative weights every evaluation | **Documentation imprecision**, not wrong loss. Fixed curriculum progress differs from fixed weights; pair counts also differ across splits | Clarify reports; if assessing objective change isolate fixed numerical weights separately |
| I7 | `explicit_attention`, `replay_last_tubelet`, `capture_spatial_attention` use explicit FP32 softmax, differing value-product precision boundaries | **Measured numerical limitation**, not universal incorrect attention. Both explicit replay and production need separate comparison | Positive control, target/parameter sanity checks, precision/gradient tests including finite directions; report failures rather than loosen tolerances |
| I8 | `explain_prefix_group` only accepts complete unpadded uniform windows by calling CLI guard in `attribute_experiment81.py`; `explicit_prefix_forward` has no validity argument | **Supported-domain restriction**; actual 80 windows fully valid | Keep guard. For new variable-length use actual prefix packing and tested valid-key/query handling |
| I9 | `attribute_experiment81.py:load_case` reloads encoder by saved path; `train_experiment81.py` full init reloads path; prepare step validates file hash, later load routines do not all independently hash it | **Conditional checkpoint drift gap**; replay/provenance checks exist, no proved mismatch. Strict state load is not identity checking | Verify immutable base file hash + processor/config hashes on every replay/resume, bind saved reps to exact checkpoint |
| I10 | `initialize_distributed` chooses CUDA device=local_rank; per-task isolated GPU visibility can instead present only device0. DDP loops require nonempty training rank, actual global count contract | **Conditional launch/config limitation**; existing two-GPU runs verified distinct assignments. Not demonstrated reason for focus | Validate actual Slurm allocation/visible devices, launcher rank mapping, uneven/zero-support cases before future run |
| I11 | `configs/model.yaml` lists historical runtime path; `data.yaml` legacy thermal mean .24/std .07 and conversion10fps; `train.yaml` points to old 14-video cache and 2000 epochs. Causal entry points do not consume these defaults | **Confirmed documentation/config family drift**. Artifact study uses explicit command settings | Mark legacy configs and entry points; update README only under separate documentation scope. Do not change YAML numbers to retroactively explain existing checkpoints |
| I12 | October base trial uses mini-batch schedule without reset; AGENTS describes 100-update full-batch default. Original final-block map uses positive dtarget/dA, not necessarily A·g | **Confirmed historical protocol/label mismatch** | Canonical rules distinguish by experiment and map kind; preserve old reports |
| I13 | Earlier attention visualizers allow clip-wise scaling, raw received attention maps or one-class target | **Documented diagnostic behavior**, incompatible with unbiased cross-source focus comparison if treated as same measure | Use native raw fields, fixed training scale, actual margin and separate signed/unsigned panels |
| I14 | All-patch ViCo source-balanced streaming and local-retention objective are not original episode loss; candidate BCE/thermal ring terms rely on unverified material identity | **Confirmed methodological limitation**, not a numerical optimizer defect | Do not repeat as localization fixes without independent cue validation; retain old checkpoints as negatives |

### 9.3 Distributed training and evaluation

The cached full-batch trainer strips sampler padding and audits global
indices. The LR search splits complete source groups (with the purity
restriction above) and sharded balanced batches. Experiment 81 shards
train and selection by source, gathers distinct evaluation features to
rank0, computes metrics/prototypes on the global intended populations.
`DistributedTrajectoryStep` differentiably gathers padded outputs,
removes temporary gather padding and evaluates the same global loss on
each rank. For replicated global loss, gather backward sums gradients and
DDP averages parameter gradients; online prefix cotangents carry that
world-size factor and must not be divided again. Prediction uses valid
scalar count, not per-rank mean of means. `replay_prefix_gradients`
synchronizes only after the last microbatch. Existing H100 provenance and
CPU regression including DDP checks are historical positive evidence,
not universal validation of new world sizes, per-rank empty data,
new targets or mixed-label groups. New evaluation must preserve one
vote per independent group, avoid padded duplicates, and rank0 alone
writes consolidated results. No allocation or jobs were requested here.

## 10. Root-cause assessment

Rank scientific priorities, not likelihood percentages. Several
mechanisms can coexist.

| Priority | Explanation | Evidence strength and verdict |
|---|---|---|
| 1 | Class/scene/acquisition confounding and absent independent liquid reference | **Confirmed dataset limitation**; shortcut availability measured; exact operational cue(s) unresolved. Highest impact on identification and next evaluation |
| 2 | Episode supervision after spatial mean | **Confirmed architecture/identifiability limitation**. Uniform readout gradient and permutation invariance at the bottleneck; temporal capacity cannot directly infer patch location. Does not prove input liquid is unused |
| 3 | Contextual token nonlocality, weak thermal detail | **Measured nonlocality**, domain/resolution/material representation adequacy HYPOTHESIS; dense and local alternatives failed with unverified targets. A local path is necessary for direct local scores but not sufficient for liquid identity |
| 4 | Attribution target, instrument, numerical and temporal aggregation | **Confirmed methodological limitations** and partial faithfulness evidence. No positive control. Production input gradient failures make a cosmetic-only account inadequate, but cannot exclude interpretation errors |
| 5 | Global semantic saturation and competing loss gradients | **Measured at particular saved states**. HYPOTHESIS as causal blocker; no evidence that simply raising ViCo or retention improves liquid shape |
| 6 | Frozen weights | **Not supported as sufficient sole cause** under matched Experiment 81. Different objectives, data and selective trainability remain open |
| 7 | Clock, padding, token norm alone or simple color scale | Each has measured effects/limitations, but corresponding controls did not solve focus. No basis for treating these as universal single-cause fixes |

**Counterfactual research question:** change only the material state of a
surface (dry vs liquid), keeping scene, camera, rendering and non-liquid
activity matched. Does the held-fixed classifier margin follow that
change? Separately, does a validated local score or faithful attribution
follow the independently supported changed material region? Present data
cannot supply this controlled comparison globally. More global fitting
or a new colormap does not resolve it.

## 11. Prioritized roadmap — proposals, not implementations

Extends the November [roadmap](VALIDATION_ROADMAP.md), retaining
O/A/B/C/D/E identifiers and approval gates. Complexity below is relative
engineering effort, compute budgets deliberately not authorized yet.
No proposed correction is classified as a demonstrated solution.

| Order | Protocol / rationale | Expected scientific value | Complexity / gate |
|---|---|---|---|
| P0 | Observation O1–O5 and provenance A: predeclare qualitative rubric, record full gallery denominator; confirm event pairs, raw acquisition metadata and actual capture timing; preserve earlier hash exposure audit | Establish what needs explaining, avoid reused test and correlated source counts | Low/metadata; rubric approval before new evaluation, no manual training ROI |
| P1 | Instrument B1 + known-cause C: target specificity, randomization, production/explicit differential comparison, localized planted-cause positive control | Distinguish wrong explanation from wrong decision; highest-impact new controlled diagnostic using existing data | Low–medium for inference, bounded small diagnostic training only after named approval |
| P2 | Existing-data rival elimination B2/B4/B5 and fixed-context teacher control | Measure scene/context/action/clock dependence, not liquid localization | Medium inference-only; distinct native resolution and perturbation controls |
| P3 | Matched acquisition D, event-grouped held-out split and independent automatic material reference | **Decisive test of liquid reliance** and spatial score; breaks class/cohort coupling without manual masks | High data effort; researcher decides feasibility; fix I1 before split implementation |
| P4 | After P3, rerun unchanged four-loss frozen baseline plus frozen layer/local probes; evaluate early/mid/final tokens, spatial resolution and actual task margin | Determine whether liquid information exists before changing architecture | Medium; train-only fit, matched evaluation and independent reference |
| P5 | Separate patch-preserving local branch/topology with validated local constraints, no MIL/decoder; compare with unchanged trajectory | Test whether retaining local information plus liquid evidence improves focus | Medium–high; explicit opt-in and bounded budget |
| P6 | Selective backbone adaptation, then possibly full/dense JEPA-style token prediction if warranted | Test representation adequacy only after data and measurement support it | High; defer all-block retraining until frozen local evidence is insufficient |

### P1: validate the instrument before diagnosing all maps

Use existing frozen/full checkpoints with immutable training prototypes.
For each method separately compare actual S, reversed S, random semantic
direction, random initialization of readout (new diagnostic copy, not
overwrite), and where useful layer-wise parameter randomization. Include
cross-source similarity reference, deterministic replay, native signed and
positive maps, absolute magnitudes, and pixel perturbation response.
Do not choose a method from cold56/10/13. Compare actual target derivative,
score or finite direction against the instrumented path, not just sign of
classification. Target sign reversal of a *signed* gradient must negate it;
positive-clipped maps need not be negations.

A synthetic known-location cause is an **instrument calibration**, not a
training mask for real spills. On a single cohort use paired pseudo-clips
with and without known inserted local signals at varied random positions,
balanced across any source groups, with held-out source/location/size
choices. Include global-cue and random-label controls. Confirm that the
planted cue causes the score difference by matched removal and add-back;
otherwise localization of that cause is not a valid positive control.
Compare peak hit fraction to known planted area/chance, attribution mass
in the planted area corrected for size, insertion/removal curves, target
randomization. Report a strength/size ladder and confidence intervals
over actual independent groups. Pass criteria and seeds must be set before
execution. If the actual synthetic cause is recognized and the map
fails, instrument and/or pooling is implicated; if both pass, validity
extends only to that cue, not real liquid. No decoder or MIL required.

### P2: isolate existing-data nuisances without claims of liquid truth

- Recompute decision margins after systematic cross-source tile swaps
  (B2), using opposite-class and same-class donor controls, seam/low-pass
  matched controls and both transplant directions. These are inference
  interventions, not spill-deleting training augmentations. Partial donor
  transfer is not proof that a cue is sufficient or necessary: contextual
  interactions and out-of-distribution seams can drive effects.
- Window shifts and actor/motion tests (B4) need scene-continuity checks;
  motion energy need not identify pouring, and a temporal median need
  not be person-free or preserve liquid. Association of margins with
  motion does not by itself prove an action cue; a flat margin does not
  eliminate action/appearance shortcuts. Use genuine observed static
  intervals only when their status is supported. Do not use a presumed
  dry first/median frame.
- Fixed-history controls for temporal teacher: use equal-length past-only
  windows shifted in time, compare real vs repeated frames with matched
  position/length/precision, frozen persistence and existing prefix
  functions. No replace-by-full-video shortcut. Test context contribution
  separately; ratio from constant clips is not additive motion
  decomposition. Converted timing cannot certify real spill dynamics.
- Geometry/provenance checks, near-duplicate candidate search and
  bidirectional matched-resampling tests (B5) can eliminate specific
  rivals, not compensate for absent crossed conditions. Keep old
  scene-group uncertainty and 76-source historical exposure explicit.

### P3: the scientifically strongest annotation-free data design

If recordings can be recovered or collected, capture verified dry and
spill states under the same camera/room/exposure, with scene/event/session
IDs, calibrated or locked gain and physical capture timestamps. Include
warm/cold/near-ambient liquid if the task covers them; sham pours (same
human activity without liquid), dark/cold non-liquid distractors, static
liquid, wall/floor liquid and people/occlusions. Randomize condition order
and keep paired-camera views in the same group. This is not a request for
hand-drawn spatial masks.

On registered same-surface matched observations, compute an independent
automatic changed-material *candidate reference*, with reliability/abstention
from sensor calibration, repeated dry/dry comparisons, scene registration,
occlusion, visible change and sham controls. A raw subtraction map is not
automatically liquid truth; test that stable non-liquid objects, exposure
shifts, shadow/reflection and moving actors do not dominate. Actual
capture status and independent sensor/physical evidence must justify the
reference. Never use model heatmaps to choose its positives. If no such
validated reference exists, report change sensitivity and qualitative
localization only, not IoU against guessed masks.

Split by verified physical scene/session/event across **both labels**.
Use group-level allocator (I1). Keep all paired views, time windows and
augmentations together. Fit normalizers, prototypes, contrastive policies,
candidate thresholds and any calibration on training only; use separate
development and once-only final scene-held-out data. Report dry/spill
paired margin differences, sham and other distractor false alarms, error
stratification and independent localization where supported. A reliable
change reference can support region-overlap/attribution-concentration
measurements explicitly named for that reference, not human-mask IoU
unless true material extent is independently certified. Synthetic
locations provide ground truth only for calibration.

### P4–P6: smallest architectural correction consistent with the four losses

**UNTESTED proposal, contingent on P1/P3 evidence.** Preserve
`L_trajectory` and immutable teacher. First compare predeclared
patch-embedding/early/mid/late selected layer descriptors, no refit to
known failures. Official multilayer probe choices (17,19,21,23) are a
reasonable late comparison, not a prescription of best spill layer.
Use matched-scene liquid/dry and non-liquid controls to ask whether frozen
local features are separable. Keep locality tests separate from semantics.

If local information exists but global readout discards it, a separate
finite-context patch feature path r[t,s] and pointwise linear/MLP score
a[t,s]=wᵀr[t,s]+b is the smallest direct local readout. It is not a
segmentation decoder or top-k/MIL pooling. Locality must actually be bounded
(e.g. patch/near-neighborhood input branch or explicitly local token
receptive field); applying a pointwise head over globally mixed final
tokens does not create locality. On independently validated matched
dry/wet region pairs, one candidate ranking term is
`softplus(m - (a_wet - a_dry))` over supported aligned locations,
with verified unchanged/sham regions constrained for invariance or
absence, absent/ambiguous patches ignored, and source/group-balanced
reduction. Do not assign the episode label to every patch. A frozen local
probe is first; only validated pair targets justify joint local training:

```text
L_new = L_trajectory + lambda_local * L_validated_local
```

This term is a proposal, **not ViCo-LWIR Eq.10 and not a claimed
reproduction of another paper**. Exact supports/margin/weight/sampling
must be justified in a later approved protocol with train-only
calibration and abstention accounting. The earlier candidate/ring loss
failed because its supports were not verified liquid; the proposed
advantage is independent material contrast, not a stronger loss on the
same bad targets. A separate local score does not prove the global
classifier uses it. Measure branch-specific localization and global
decision faithfulness separately; only if justified compare a direct
patch-sensitive decision readout without MIL.

If this frozen representation cannot distinguish verified local evidence
from matched distractors, test small adapters or selected encoder blocks
against frozen controls. Consider dense/patch predictive objectives
and teacher geometry only then, under an explicit compare-by-update and
exposure budget. The original JEPA masked predictor is a separate opt-in
research hypothesis, not an assumed drop-in repair. Preserve causal
observations and valid target indices. Freeze early versions if they
already retain useful cues. Do not blindly unfreeze all layers again,
raise contrastive weight, enforce sparse attention, or tune the map
colors as a proxy for liquid learning.

### Acceptance and stopping rule

The next named experiment must have a rival hypothesis, a measurable
pre-registered decision rule, source/group partition, no-training
recognition baseline, instrument checks, seed(s), exact output scope,
compute ceiling and independent skeptical/statistical review per the
shared standards. Quantitative claims use independent group units,
not repeated windows/frames. Support a localization improvement only
after it passes both target/reference validity and independent localization
acceptance, while reporting recognition separately. Without the needed
data or reference, keep C3/C5/C6 unresolved. Do not convert user example
heatmaps into supervised regions or require manual annotations.

**Recommended next approval:** a bounded attribution-instrument
diagnostic protocol (P1, with P0 provenance/rubric preparation) and
discussion of matched acquisition P3. No correction code or experiment
is authorized by this report. The researcher must approve a named
protocol and budget first.

## 12. Remaining limitations and documentation synchronization

- Code-level reasoning identifies definite interfaces, incompatibilities
  and conditional risks; no new runtime regression, upstream parity or
  localization check was executed. Earlier negative outcomes are not
  erased by this review. Full-gallery qualitative denominator, scene IDs,
  paired-camera identity, material ground truth, capture timing and
  exact operational shortcut remain unresolved. No claim of absence
  of any liquid representation follows.
- The November literature scout's paywalled sources remain partly verified,
  and the present review does not establish a novel method or exhaustive
  literature coverage. Primary-source sections opened above establish the
  V-JEPA interface and attribution distinctions; the local ViCo PDF supplies
  its loss and acquisition protocol.
- `AGENTS.md` remains the canonical operational guidance; the research
  index and this report hold shared findings. `.codex/config.toml` and
  `.codex/README.md` point agents toward that common guidance rather than
  maintaining a second scientific record. `CLAUDE.md` retains role-specific
  workflow and links. No model, loss, YAML experiment config, dataset,
  cache, dependency, previous report or figure is changed.
- Historical original checkpoint source snapshots are incomplete, and
  reports/datasets/checkpoints are gitignored. Keep future code/data/hash
  and execution provenance. This versioned research document depends on
  local primary artifact paths; transferring just the Git repo does not
  transfer the experiment evidence.

**Documentation verification:** parsed the project TOML, checked its only
setting against the official Codex config reference, verified the instruction
size is within the configured limit, checked 162 local Markdown link targets
and ran `git diff --check`. The stale research-template document link is
recorded as a historical unavailable path. All tracked changes are research
Markdown/agent guidance plus the new project-local .codex files. No
runtime tests were run or claimed.

**Final verdict:** discrimination of the current source labels is real.
Spatially grounded recognition of liquid is unproven, and known examples
fail the desired focus. The strongest next action is a calibrated,
falsifiable measurement and better acquisition support, not another
uncontrolled global or patch-level optimization.
