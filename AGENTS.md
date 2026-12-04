# Repository instructions — thermal spill video representation learning

This file is the canonical **operational** guidance for all coding agents in
this repository. [docs/research/README.md](docs/research/README.md) is the
single research-documentation index. Claude's role-specific entry point is
[CLAUDE.md](CLAUDE.md); Codex's project setup is in [.codex/](.codex/).
Do not maintain a second research history in agent-specific memory or config.

## Read first: current research status and evidence

- [4 December execution follow-up](docs/research/SPILL_GROUNDING_FOLLOWUP_20261204.md): current confirmed same-event provenance, known-cause calibration, real temporal failure, repaired grouped recognition and spatial audit. Supersedes earlier candidate pair and approval-status statements.

- [2026-12-04 V-JEPA 2 architectural audit](docs/research/VJEPA2_ARCHITECTURAL_AUDIT_20261204.md):
  current synthesis, live dataset/historical-exposure checks, exact architecture,
  implementation issue register and prioritized roadmap.
- [Experiment ledger](docs/research/RESEARCH_STATUS.md) and
  [evidence analysis](docs/research/EVIDENCE_ANALYSIS.md): all completed
  research, including Claude's November 10 audits.
- [Open hypotheses](docs/research/OPEN_QUESTIONS_AND_HYPOTHESES.md),
  [literature notes](docs/research/LITERATURE_NOTES.md), and
  [validation roadmap](docs/research/VALIDATION_ROADMAP.md). Apply the
  December audit's qualifications to these historical proposals.
- [Scientific standards and approval gates](docs/research/SCIENTIFIC_STANDARDS.md)
  and [agent workflow](docs/research/AGENT_WORKFLOW.md).

- [4 December dual-polarity/depth study](reports/experiments/spill_windowed_jepa_comparison_20261204/report.md):
  latest bounded opt-in comparison, including official V-JEPA2.1 dense
  features, full24/last4 trainability and unchanged-cell context consistency.
  Read before another freezing, layer or spatial-loss correction.
  The [current resume point](docs/research/README.md#current-resume-point--4-december-2026)
  links all artifacts and the [three-page explained research brief](reports/experiments/spill_windowed_jepa_comparison_20261204/research_summary_3pages_explained.pdf).
  The final 21-readout comparison has no complete dual-sign gate pass.
  Use the [verification record](reports/experiments/spill_windowed_jepa_comparison_20261204/verification.json)
  for historical H100 provenance (six 100-update arms; 310+28 tests passed,
  four skips), not as proof of real spatial localization.

**Both dark and bright spill appearances must be retained.** The owner
confirmed bright droplets may occur in folders named cold; do not infer
physical temperature labels from these MP4s. Latest same-budget local
full24 training actually changed all292 encoder tensors but did not solve
focus. Frozen intermediate local readouts recover more generated support
than final tokens. Context consistency reduces synthetic off-support
spreading and some extra-file false alarms; every complete two-sign proxy
gate still fails. Qualitative wall response improves in cold56, but the
bright dots in cold62 remain weaker than unrelated person responses.
Use the exact evidence and fixed thresholds in the linked report;
do not select a favorable layer or tune color scales on these examples.
The canonical global four-loss model/checkpoint remains unchanged.

**Localization remains unsolved.** The subsequent local counterfactual
branch has improved direct local responses on some dark spill examples,
not proven material identity or original classifier attention. See the
[local branch report](reports/experiments/spill_local_counterfactual_comparison_20261204/report.md):
cold-directed raw and hard-clean patch heads pass generated-support gates;
the latter alerts all14 event-excluded cold views but also20/38 clean
sources. Do not call this accepted localization or a production detector.
Low loss, good class retrieval, excellent
t-SNE and source-level recognition do not establish liquid identity or
unseen-scene generalization. Full encoder fine-tuning, spatial heads,
all-patch ViCo, mirror consistency, automatic targets, alternative dense
features, local thermal readouts, elapsed clocks and attribution corrections
have not demonstrated reliable liquid focus. Preserve those negative
results. The December audit identifies historical corpus exposure of all
76 additional sources and a mixed-label scene-splitting incompatibility.
Neither is a proof that a particular current checkpoint trained on those
76 sources or that the network uses exclusively context. Read the linked
audit before changing anything.

## Approval and research scope

- **Current handoff: bounded investigations completed; localization unsolved.**
  The researcher authorized real-data investigation and corrective diagnostics,
  which are recorded in the December execution follow-up. This synchronization
  is documentation only, not a new approved experiment or a live allocation.
  Resume scientific investigation from the latest evidence when requested.
  Record each new protocol's scope, files, compute ceiling and output
  directory. Preserve the scientific gates and canonical four-loss model.
  Do not infer implementation approval from a report, prior completed run
  or agent recommendation.
- Keep the original four-loss pipeline, frozen teacher, existing checkpoints,
  caches, reports and figures intact. New architecture/loss experiments are
  opt-in and have new output directories. Do not change default behavior
  as part of a diagnostic.
- **No manual spatial annotations, MIL (including top-k instance pooling
  against a bag label), or segmentation decoder** under current constraints.
  Do not require manual points as a precondition. User images and descriptions
  are qualitative expectations; never turn them into training ROIs or pseudo
  truth. Do not use the known failures to choose a layer, head or threshold.
- Do not rerun expensive global training/LR search to improve t-SNE or the
  look of attention. Prioritize the roadmap's measurement validation and
  matched-acquisition evidence. Small synthetic instrument-control
  experiments are distinct, and are not real-liquid localization experiments.
  The completed December control failed the recognition/attribution acceptance
  gates; never report the direct synthetic probe as a liquid detector.
- Evidence labels: VERIFIED (primary artifact/code read), REPORTED (prior
  prose), INFERRED (deduction), HYPOTHESIS (rivals/falsifier required),
  UNTESTED (proposal) and UNKNOWN (missing evidence). Record evidence paths
  and do not upgrade prior claims without checking the artifact.
- Distinguish class fit, additional-file recognition, causal liquid
  dependence, attribution concentration, localization and scene
  generalization. Prediction of contextual teacher features below
  persistence is not physical spill dynamics.

## Authoritative pipeline and experiment families

Current causal path:
[`scripts/extract_causal_video_features.py`](scripts/extract_causal_video_features.py),
[`scripts/train_trajectory.py`](scripts/train_trajectory.py),
[`src/vision_model/training/trajectory.py`](src/vision_model/training/trajectory.py),
[`src/vision_model/training/vico.py`](src/vision_model/training/vico.py).
The October split-aware batch trainer is
`scripts/tune_trajectory_lr_batch.py`. Experiment 81's separate matched
arms use `scripts/prepare_experiment81.py`, `scripts/train_experiment81.py`
and `training/online_trajectory.py`. Read the [architectural audit](docs/research/VJEPA2_ARCHITECTURAL_AUDIT_20261204.md)
for their differences. Do not treat old Gaussian, SupCon, margin,
annotation, MIL/decoder or patch/dense experiment scripts/configs as the
authoritative path. In particular:

- `train_trajectory.py` is an **all-cache-source optimization study**.
  It does not hold out 16 files. Use the appropriate split-aware runner
  for selection and independent evaluation.
- The standard extraction CLI default is 64 frames at 4 fps. The current
  80-source studies actually used centered **12-frame** windows. Do not
  conflate windows, source exposures or epochs. All actual 12-frame
  windows are complete. The hypothetical 64-frame schedule has class-
  dependent valid lengths (December audit §3.4); match real context
  support before testing longer windows.
- Standard cached full-batch defaults: seed239, 100 optimizer updates
  (one epoch/update), AdamW LR 1e-3, WD0, epsilon1e-12, norm clipping5,
  state reset once before update21 (after 20-update curriculum).
  The October base checkpoint instead used batch32, peak LR5e-4,
  warmup/cosine and no reset. The two Experiment81 arms used full-batch
  training; full-arm encoder LR1e-5. Preserve recorded settings;
  comparison/visualization must be checkpoint-specific.
- Legacy `configs/{model,data,train}.yaml` and earlier README/cluster
  material describe other experiment families (Gaussian/14-video,
  thermal normalization, older conversion timing). They do not drive
  the causal trainer. Do not silently migrate them or historic artifacts.

## Dataset and evaluation independence

- User-confirmed cold event groups are consecutive IDs (2,3),(4,5),...,(78,79),
  39 events total. Use the opt-in exact allocator
  `src/vision_model/training/grouped_split.py` for future grouped allocations,
  keeping every known event together; support mixed-label scene groups when
  those identities become available. Clean singleton groups are bookkeeping,
  not confirmed scenes. The original split had five train/selection overlaps;
  the repaired 80-source run changes six memberships and has zero known cold
  event overlap. Only MP4 data are available; there are no verified matched dry recordings
  or radiometric references. See the current follow-up for measured results.

- Authoritative corpus: `/home/olemou/videos/manifest.jsonl` and its
  `clean/`, `cold/` MP4s. `data/labels.py`: clean=0, cold/warm=1.
  The current manifest has no warm examples. Current data/identity,
  duplicate groups and exposure counts are in the December audit §3.
- The 80-source study uses 64 train + 16 repeatedly reused development/
  selection sources (40 clean,40 cold). The 76 additional files are
  excluded by ID/hash from this study but all were used by hash in an
  earlier 156-source LR study. No pristine final test or verified
  scene-held-out split exists in the current corpus.
- Source_sequence is a file/folder handle, not a verified camera/scene/
  event ID. The adjacent cold-ID camera-pair hypothesis is unconfirmed.
  Treat possible pairs conservatively in sensitivity analyses; never
  certify them as scenes without provenance. Adjacent-duration pairs
  cross existing split boundaries. Do not call the 17 cold excluded
  files without a presumed partner independent events.
- The researcher confirmed no shared dry/spill scenes. The only
  resolution-crossing clean file `clean_folderImage81` is a pooled
  image sequence with scene changes, not a matched dry recording.
  Do not assume any first frame or temporal median is clean, person-free,
  or a material reference. The legacy `dataset/liquid_test/` collection
  is not verified paired dry/wet data.
- Labels derive from filenames, not verified per-pixel materials.
  The 15 fps manifest timing is conversion/playback time, not measured
  capture time. Record that distinction. The MP4 representation is
  not calibrated raw thermal data.
- Reject byte-identical source videos before training. Track aliases,
  near-duplicate candidates and actual scene/session/event/paired-view
  provenance. Assign all windows/views of a group to the same split.
  The existing `lr_search.source_split` rejects mixed-label groups;
  it cannot be reused unchanged for a scene containing both dry and
  spill. This is a known future-design issue, not a direction to edit now.
- Fit every prototype, threshold, normalizer, selection policy and
  reference bank on training only. Evaluate in original embedding space:
  report prototype accuracy, AUROC/AP, retrieval with training gallery,
  min positive cosine, max negative cosine, min separation and worst
  positive-pair loss. Include frozen untrained feature and pixel-statistic
  baselines. t-SNE is descriptive, with split/arm markers; not test proof.
- Use independent event/scene units for uncertainty, not repeated
  windows or frames; before those IDs exist, clearly qualify counts.
  Cold56 is training; cold10 and cold13 are selection. The full 40-cold
  focus miss rate is unknown.

## Encoder, sampling and representation contract

- Default backbone: `facebook/vjepa2-vitl-fpc64-256`, strictly loaded
  via `load_pretrained_encoder()`. Use the actual HF configuration and
  checkpoint hash; consume all encoder keys. The default is **frozen
  encoder + trainable trajectory adapter**, not end-to-end JEPA
  pretraining/fine-tuning. The official pretrained masked-patch predictor
  is not part of the current model.
- Local encoder input [B,3,T,H,W], Conv3d 2-frame/16×16 tubelets,
  24 blocks,16 heads,width1024. Preserve the V-JEPA 2 checkpoint's
  legacy RoPE frequency-pair layout. It matches the upstream checkpoint
  despite the documented upstream quirk. Never silently use the 2.1
  rotation for V-JEPA2. The historical FP32 HF parity check is narrow.
- Preserve `temporal_context_policy=past_only_prefix_last_tubelet_v1`:
  encode observed prefixes separately, keep the final tubelet,
  average its S spatial tokens (256 at 256-square). Final tokens are
  globally contextual, not local material descriptors. The adapter
  receives [B,T,1024] with no spatial index; its attention selects times,
  not pixels. Padding-only contextual tokens can carry class information.
  Content-only pooling alone failed focus (see December audit).
- Complete observed frames only; repeated tail frames do not contribute
  to encoder, attention, pooling, alignment or prediction. Retain masks,
  both frame indices per tubelet when available, end timestamps and
  sampling policy. Do not use full-video encoded features as causal
  prefix targets. Test different context lengths as explicit diagnostics,
  not silent teacher replacement.
- Use `OfficialVJEPA2Transform(preserve_field_of_view=True)`. Resize
  whole frame into 256×256, mean-valued letterbox, checkpoint normalization
  mean (0.485,0.456,0.406), std (0.229,0.224,0.225), one 1/255 rescaling.
  This is checkpoint normalization with project-specific full-FOV
  spatial handling, not official center-crop policy.
- Supported `ThermalAugmentor`: one clipwise brightness b~U(.9,1),
  contrast c~U(.85,1), per-frame/channel spatial mean mu,
  `round(b*(c*x+(1-c)*mu))`, whole-clip horizontal flip p=.5.
  Store deterministic local generator seeds and policy. The recent
  bank has identity+mirror+8 seeded thermal views, two distinct
  chosen per source per update; fixed identity/mirror evaluation. It is
  a finite pre-encoded bank, not fresh augmentation each epoch.
  No crop, erase, cutout, elastic/frame-local random geometry or
  temporal reversal in training; inference-only interventions require
  separate controlled protocols.
- Cached/detached teacher features have no end-to-end classifier gradient
  into V-JEPA. A separate differentiable forward is required, with
  exact recorded model/precision/batching. Full Experiment81 updates
  all encoder groups through pooled-feature cotangent replay while
  immutable teacher targets stay detached.
- Default clock policy absolute. `--clock-policy relative_prefix` is
  opt-in elapsed-clock inside the adapter; real prediction deltas
  unchanged. Load using recorded policy, reject resume mismatch.
  Never silently reinterpret an old checkpoint.

## Authoritative four-loss objective

`L = L_ViCo(z_episode) + 0.1 L_align + 1.0 L_predict + 0.1 L_keep`.

`TrajectoryModel`: 1024→128, learned timestamp input, two causal
Transformer layers (four heads), zero-initialized residual up projection;
half time mean/half event-weighted pooling of normalized states;
1024→64→128 normalized semantic embedding. Distinguish event weights
from self-attention. Dynamics/future MLP is **not** the official JEPA
masked-token predictor.

- ViCo-LWIR Eq.10 code uses per-positive competition with negatives,
  not a shared-denominator SupCon or an entropy shift. For normalized
  z, s_ik=z_i^T z_k, tau=.1, epsilon=1e-6:
  `ell_ij=softplus(log(sum_neg alpha_ik exp(s_ik/tau)+epsilon)
  -s_ij/tau-log(w_ij))`; average over positives, then anchors.
  Eq.7 sqrt(negative count) stays; Eq.6/8 uncertainty-rank curriculum
  applies weight1 for same-original source view pairs, weighted
  different-source same-class positives. Mining weights detached;
  compute semantic small loss float64. Evaluation uses fixed final
  curriculum **progress**, recomputing pair weights from current
  similarities. Do not claim fixed numerical weights across updates.
- Align: Smooth L1 of matched-view dynamics at valid times.
- Predict: normalized frozen future prefix targets at horizons1,2,4;
  add future_delta from dynamics and real timestamp delta to normalized
  state; sum errors divided by valid scalar target count. Report
  persistence separately. Keep: Smooth L1 normalized adapted/frozen
  teacher states at valid times. Targets detached.
- All four objectives see spatial means. No term knows liquid geometry.
  Patch ViCo with inherited labels is a distinct failed experiment;
  the ViCo-LWIR paper uses patch-level representations with weak image
  labels and controlled acquisition, not ground-truth patch labels.
  Follow the audit's loss comparison; do not call new ranking,
  local-retention, mirror or partial BCE terms original Eq.10.
- Do not call 100 updates fully converged simply because semantic loss
  is tiny; report unweighted/weighted terms, temporal slopes and
  update/exposure counts.

## Attribution, locality and acceptance

- Explain named scalar and actual checkpoint. For prototype decision
  use spill-minus-clean cosine with immutable train-only prototypes,
  verify representation/cache/checkpoint identities and source ordering.
  A single cosine/reference feature is a different target. Legacy
  automatic prototype utilities assume fitted-source-only records;
  do not use mixed-split files there (issue I3).
- Distinguish raw class-independent received attention, rollout,
  temporal edge gradients, event pooling, conditional spatial
  attention-key gradients, logit VJP, signed feature contributions,
  input gradients, perturbation maps and local detector scores.
  Original October final-block method uses positive dS/dA; Experiment81
  final-block A×gradient and all-layer positive gradients are different
  adaptations. None is an official V-JEPA spill interpretation or
  exact original LeGrad/AttnLRP. Never invent CLS.
- Capture probabilities used in actual value product; check causal/
  validity masks, both tubelet frame indices, layer/head aggregation,
  production/explicit parity **and** self-replay. Softmax-logit derivative
  `A*(g - sum_key(A*g))` is a distinct diagnostic. Summed raw prefix
  maps have unequal exposure opportunities; don't change a true input
  VJP by arbitrary division.
- Use all heads for declared diagnostic, training-only shared
  magnitude scales and native grids, no per-frame normalization,
  flattering head selection or cosmetic smoothing. Label zero/blue
  as low response, not guaranteed non-spill. Raw rollout is not
  class-specific; sign and saturation must be visible. Temporal
  heatmap overlays cannot identify pixel regions.
- Input removal must recompute all affected prefix features and
  reproduce unperturbed saved output first, including precision/batch.
  Compare matched random removals and multiple fills. Model-context
  interventions and token substitution are not real-input removal.
  Failed IG completeness and failed focus remain failures.
- Positive-control and target/parameter-randomization validation
  precede strong interpretation. No current masks or independent
  liquid reference. A known synthetic cue tests instruments only.
  For real annotation-free localization use validated matched
  dry/spill or independent physical material evidence, with
  registration, exposure, occlusion, sham/distractor controls and
  abstention; never call unverified differencing or automatic novelty
  maps ground truth. Where a valid reference is absent, report
  qualitative focus and decision sensitivity only, no invented
  mask-IoU/pointing metric. Separate clean false alarms.
- Keep original global trajectory and proposed local detector claims
  distinct. Local scores on contextual tokens are not necessarily
  local features. A trainable finite-context spatial path and
  independently supported target are a conditional correction,
  not an accepted solution. Prior candidate/normal/dense/local
  methods are described in [local-thermal](docs/local-thermal.md),
  [dense-spill](docs/dense-spill.md), [experiment81](docs/experiment81.md).
  Earlier local ranking uses clean absence plus candidate/ring margin;
  noisy candidate identity and incomplete coverage remain unresolved.

## Approved execution, provenance and verification

These rules apply **after explicit approval**, not during the current audit.

- Check actual live Slurm allocation/host, visible GPUs and rank mapping,
  use explicit srun steps; never spoof SLURM_JOB_ID. Historical allocation
  IDs are evidence only. Keep experiments reproducible and within budget.
- Every rank owns distinct samples. Global valid counts and proper
  differentiable gather/DDP averaging; no duplicate sampler padding in
  eval; nonempty rank/zero-target assumptions must be validated. Only
  global rank0 writes consolidated results. Preserve matched splits,
  seeds, views, precision, optimizer budgets in controls.
- Save settings, exact command, code snapshot/hash (dirty HEAD alone
  insufficient), manifest/source hashes, checkpoint and processor hashes,
  logits/embeddings, train-only prototype provenance, frame/clock policy,
  logs, GPU/Slurm identity, actual updates and all plots/raw data.
- Run focused tests then full pytest after model/loss/transform/cache/
  attribution changes, with relevant GPU checks separately. Latest
  historical [verification](reports/experiments/spill_context_locality_20261106/verification.json)
  is 257 pass/4 skip (one missing CUDA on login node, three generated
  dataset tests). It does not establish new code validity or spatial
  success. Prefer .venv/bin/python if installed; verified historical env:
  ```bash
  LD_LIBRARY_PATH=/home/olemou/miniconda3/envs/torchgpu/lib \
  PYTHONPATH=src:scripts OMP_NUM_THREADS=4 \
  /home/olemou/miniconda3/envs/torchgpu/bin/python -m pytest -q
  ```
- Documentation-only work: local link/consistency checks and
  git diff --check, not training or test reruns. Preserve previous
  reports/checkpoints/figures including superseded and negative results.
  Research facts live in the shared research index/ledger, not copies
  in agent configs. README executable defaults must stay accurate;
  changes to other experiment docs/configs need corresponding scope.
