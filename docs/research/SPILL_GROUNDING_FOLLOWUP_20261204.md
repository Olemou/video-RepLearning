# Spill grounding: execution follow-up, 4 December 2026

This is the current experiment-level follow-up to the same-day
[V-JEPA 2 architecture and literature audit](VJEPA2_ARCHITECTURAL_AUDIT_20261204.md).
The owner subsequently authorized opt-in diagnosis and corrective work on
the real dataset and live cluster allocation, using subagents and visible
progressive experimental figures. The earlier research-only phase has
therefore ended for the bounded diagnostics recorded here, not for arbitrary
retraining, changes to canonical defaults or collection of new data.
No manual annotations, MIL or segmentation decoder. User feedback on
liquid location remains qualitative, not a source of training ROIs.

## Latest handoff: completed work and next decision

**VERIFIED (4 December 2026).** The opt-in grouped, local-counterfactual
and windowed-JEPA investigations documented below are completed.
The latest six-arm windowed experiment has 21 tested readouts and
**zero complete dual-polarity proxy-gate passes**. The full results and
limitations are in the [primary report](../../reports/experiments/spill_windowed_jepa_comparison_20261204/report.md),
[all-head tables](../../reports/experiments/spill_windowed_jepa_comparison_20261204/tables.md)
and [verification record](../../reports/experiments/spill_windowed_jepa_comparison_20261204/verification.json).
See the final section below for the measured comparison and visual examples.
The separate [three-page explained PDF](../../reports/experiments/spill_windowed_jepa_comparison_20261204/research_summary_3pages_explained.pdf)
defines each loss and metric, clock/fit legend, heatmap score and
all-block propagation quantity. It adds no experimental result.

**Resume from evidence, not another unfreezing trial.**

- The original global four-loss checkpoint is unchanged; its strong
  grouped recognition and t-SNE are not localization evidence.
- Both dark and bright appearances are required, even in the cold-labeled
  directories; display polarity is not a verified physical temperature.
- Independent windows and intermediate readouts recover generated cues;
  all-block adaptation and four-depth local supervision did not establish
  real-liquid focus. The context-invariance correction is the latest
  opt-in research candidate, not an accepted detector. Retain its
  trade-offs, failed gates and illustrative real-image misses.
- The unresolved scientific question is material identity: separate liquid
  from human heat, folds, shadows, reflections, scene geometry and capture
  cohorts. Existing MP4s have no verified masks, radiometry or matched
  same-scene dry/spill references. Do not invent them, infer a dry first
  frame or derive training ROIs from user examples.
- Continue with a falsifiable, independently validated, annotation-free
  material-evidence protocol when requested. Do not reinterpret direct
  local scores as old global attention, tune on known failures, repeat
  expensive full fine-tuning simply for better curves, or claim a spatial
  accuracy from generated AP. No manual annotation, MIL or decoder.
- All completed run outputs and checkpoint references remain in their
  existing directories; large checkpoints and the official 2.1 archive
  are referenced on shared scratch. Recheck existence/hash and any live
  allocation for future approved runs; old Slurm provenance is historical.
  This documentation handoff launches no training or inference and gives
  no new approval. Future implementation follows the current user request
  and recorded scope, preserving the original pipeline.

## New provenance — confirmed physical-event grouping

The researcher confirmed: **“Yes, those consecutive pairs are the same
event”** for cold IDs (2,3), (4,5), etc. They also confirmed only the MP4s
are available, with no raw radiometric frames or verified same-scene dry/spill
recordings. This is researcher-supplied event provenance, not verified
camera calibration or exact capture timestamps. It supersedes the November
candidate-duration pairing; clean scene/session identity is still unknown.
The existing file/scene confounding and historical exposure remain.

[Event provenance report](../../reports/experiments/spill_event_provenance_20261204/report.md)
and [results](../../reports/experiments/spill_event_provenance_20261204/results.json)
enumerate all39 known cold events. Five events crossed original train/selection;
21 further source-excluded cold views have a training partner. Only seven
cold events (14 clips) are completely excluded from the original80.
On the post-hoc subset of 14 cold and 38 clean clips, saved frozen/full/elapsed
checkpoints classify 52/52, 51/52, 51/52, respectively, all seven cold pairs
correct. This shows known cold-event leakage is not sufficient to explain
the recognition success. Not a scene-independent, historically untouched
or event-balanced test.

## P1 — instrument and representation calibration

[Known-cause report](../../reports/experiments/spill_known_cause_20261204/report.md).
Tested a localized, generated, mean-preserving non-liquid marker on 40
real clean bases (32/8), both cue/no-cue variants per base, both mirror
views, with the frozen causal encoder and original four losses, H100 job
28528429. Both 100-update seed arms rank 8/8 matched selection pairs
correctly, but classify only 11/16 and 10/16, so predeclared recognition
gate failed. Exact restoration reverses the artificial intervention.
Production input-gradient magnitude, final attention-times-gradient and
all-layer positive attention-probability gradients each miss all eight
strong-cue peak tests. Normalized-logit sensitivity and class-agnostic
rollout hit four. This does not certify any method; the classification
gate failed, strict BF16 gradient reversal failed, and explicit attention
has a measured production discrepancy. Deterministic forward changes
the numerical function; do not silently substitute it.

A direct spatial probe with the *generated support* as training target
recovers artificial marker information from frozen features: patch
embedding/block5/block11/final norm selection cell AP .675/.661/.739/.523,
peak hits 6/6/8/7 of8 (one seed, not material localization). In the same
source-separated control the fraction of paired-token perturbation mass
inside the cue drops from 1.0 before attention to .518/.350/.178 through
those contextual levels. Evidence for local information recoverability
and contextual spreading, not for a generally optimal block or a real
spill target. The original trajectory receives spatially averaged tokens,
and the direct probe gets synthetic spatial labels; pooling is not the
only isolated variable. Known artificial localization must never be
reported as real liquid accuracy.

## P2 — real temporal evidence

[Full-real-corpus change audit](../../reports/experiments/spill_temporal_change_20261204/report.md):
36 real frame indices across each of156 byte-unique whole clips, robust
global translation/affine verification, replicated early-late change
and null orders. 34 measured (10 clean,24 cold); four training-clean
sources pass, insufficient to fit the specified threshold. Calibration
abstains. No verified local targets. Cold3 already has wall liquid at
frame0; later floor traces are visible, but registration support fails
(17/36). Static liquid is outside the measurement's claim.

[Paired-event timing audit](../../reports/experiments/spill_paired_event_timing_20261204/results.json):
both P2 views measured in just 7/39 events. Across all39 true pairs,
raw normalized-playback rank-change correlations average .190 vs .032
with shuffled odd partners; highpass change .317 vs .050. Registered
rank change on seven pairs has little excess (.032 vs .027); registered
highpass .269 vs -.001. These support shared appearance activity,
not necessarily liquid; synchronized actors, camera and other event
signals remain plausible. Neither paired timing nor repeated
appearance means matched pixel geometry. No liquid target accepted.
Chronological and paired-contact-sheet galleries are preserved.

[Background registration correction P2b](../../reports/experiments/spill_background_registration_20261204/report.md)
uses systematic tile consensus with held-out spatial verification and
unchanged temporal/clean calibration gates. Coverage 42/156 vs34/156
(14 recovered, six lost); cold3 17→36 valid registrations, but cold2
partner still abstains and cold13 loses support. Four train-clean files
still cannot calibrate. The fixed raw-unit review of all42 measured
sources highlights part of the emerging floor trace, but also the
moving person; persistent wall liquid remains largely blue in cold3
and cold56. Clean8 q99=.0190 exceeds cold56=.00767. This directly
rejects an accepted change-only material target even after improved
registration. No real spatial loss trained on it; the original
151 records and explicit five-source recovery are preserved.

## P3 — corrected real 80-source evaluation

[Grouped four-loss baseline](../../reports/experiments/spill_event_grouped_80_20261204/report.md).
Implemented a new exact mixed-label whole-group allocator and opt-in train
script, preserving all80 IDs, identical cached frozen teacher, original
four-loss objective and initialization, seed239, 100 updates per arm.
Six source memberships changed, confirmed cold group overlap five→zero,
64/16 balanced source counts. There are six cold events among the eight
cold selection views. Clean singleton identities are not known scenes.
Frozen absolute/elapsed models both classify 16/16 selection files, with
ROC AUC/mAP 1.0. Selection total .02637/.01655; prediction .02354/.01604
vs persistence .04011. **Mean decoded RGB alone and untrained frozen
teacher mean also reach 16/16.** Recognition and improved temporal
optimization do not establish a learned spill region. Current fit
objective and training defaults are unchanged. This corrects the
mixed-label grouping capability for opt-in studies; it does not silently
change or reinterpret historical split assignments.

The native input-gradient and conditional attention extraction replay
these exact new checkpoints with fixed train-only prototypes, all
selection sources plus known failed examples. Numerical differences
between explicit and production forwards are recorded. A source-frame
caption indexing error was caught and corrected in a separate gallery;
raw maps never changed. [Spatial replay report](../../reports/experiments/spill_event_grouped_80_20261204/spatial_report.md):
21 sources, two arms, all6 tubelets (126 corrected paired figures).
All42 production feature replays exact; explicit forward differs up to
.35867 in features. Only 1/8 training-calibration repeat/reverse VJP
checks passes the exploratory 1% criterion. Median approximately 60%/
63% of pixel-gradient magnitude lies on the 25% letterbox cells (not
a causal fraction of the real image decision). Cold10 and cold56 still
miss visible liquid despite correct recognition. See corrected_gallery/
for exact frame captions and shared scales. All raw maps retained.

[Weighted gradient audit](../../reports/experiments/spill_event_grouped_80_20261204/loss_gradients/report.md):
using fixed initial/final training batches, ViCo dominates initial
parameter gradient (L2 24.04 /16.48); by update100 it falls to .000326 /
.00000305, while prediction dominates both (.00640/.01368).
Gradient sum replay verified. This supports easy semantic satisfaction,
not evidence other losses cause poor focus. Teacher remains frozen; the
pooled-input derivative is diagnostic, not an encoder update.

## Prioritized scientific decision

1. Adopt confirmed event grouping for future development allocation;
   whole known groups also must be excluded from final evaluation. Do
   not infer clean scene identity or convert the existing corpus into
   a newly independent test.
2. Keep the original four losses for the global temporal representation
   and preserve causal sampling, frozen teacher and earlier negative
   results. Elapsed clock is a recorded opt-in improvement, not a
   localization repair.
3. A genuinely local, finite-receptive-field path is defensible, but
   not sufficient. The paired known-cause probe demonstrates why spatial
   evidence should be trained and tested directly. Never use all positive
   episode patches, generic high attention or appearance motion as
   liquid positives.
4. The tested tile-consensus alignment improves some registrations, but
   appearance-change-only targets still fail. Require independently
   supported material-specific local evidence before any auxiliary loss.
   A dynamic change cue cannot learn already-present static spill from
   temporal difference alone. Different camera views must not be treated
   as pixelwise correspondences without verified geometry.
5. The strongest unresolved obstacle is identification of liquid versus
   acquisition/scene/moving-object features, not choice of heatmap
   palette. For a future *validated* local target, keep all four temporal
   losses and add a separate opt-in local objective and report its own
   scores/faithfulness. Do not define or train on invalid candidates just
   to get yellow/red spill-looking maps.

No claim of real-liquid localization accuracy, mask IoU or independent
scene generalization is established. All relevant results are linked
above; original experiment artifacts and canonical four-loss code are
unchanged. Agent roles were used for independent scientific advice, code
review and scoped implementation; primary artifacts, not agent agreement,
support the findings.

## Software verification

[Full suite](../../reports/experiments/spill_known_cause_20261204/full_suite.log):
293 passed, 4 skipped, one existing scalar-conversion warning; the CUDA
unit skip is on the CPU test host and three require absent generated data.
Actual H100 runs were separately executed on allocated 28528429 steps and
replayed; passing software tests are not localization acceptance.

## Scope of implementation fixes versus untested conditional risks

The preceding architectural audit's I1 is corrected in the new exact allocator;
I2 is avoided by the explicit split-aware runner; I3/I9 are checked in this
run by checkpoint, split, cached source/encoder identity and train-only
prototype replay. The caption-index issue in the new renderer was corrected
without altering raw maps. I6/I12/I13 interpretation is clarified in figures
and reports; I7 remains a **failed** numerical explanation acceptance check.
The actual windows are all complete, supported by the uniform-prefix
validity contract (I5/I8). P2/P2b use verified source headers and stored
actual frame indices. No claim is made that legacy TorchCodec metadata
checks, above-source-rate sampling, variable-length attribution, arbitrary
multi-rank launcher/device mapping, generic legacy reference loaders or
historical config families (I3/I4/I5/I8/I9/I10/I11/I12) have all been
redesigned or validated. The original pipeline intentionally remains
unchanged, and no legacy conditional limitation is promoted to a measured
cause of the current spill miss. I14, unvalidated material targets, remains
the critical unresolved scientific issue.


## Subsequent authorized local counterfactual branch

The researcher subsequently authorized “create another branch or folder and
do the new direction you suggested ... go head.” New isolated executable
[folder](../../experiments/spill_local_counterfactual/README.md) and
[comprehensive comparison report](../../reports/experiments/spill_local_counterfactual_comparison_20261204/report.md).
Four opt-in H100 experiments on the same repaired 80-source cohort,
100 updates each, two strictly finite-context local scorers per run.
Original global four-loss trajectory, final embeddings and prototypes
reproduce bit for bit in all four; local head is disjoint, NOT improved
attention of original classifier. Native local stride8 grid, bounded
48px Chebyshev field, raw relative features and optional frozen DC-free
overlap patch projection derived from actual V-JEPA weights. Generated
support only, no real cold patch labels. No MIL, no decoder.

- First paired rank+specificity+clean objective has exact downward
  logit-offset degeneracy. Paired differences can localize generated changes
  while raw score remains blue. Positive generated-support BCE anchor
  addresses the offset; both-sign tasks still fail specificity/real alerts.
- Cold-directed negative display-contrast proxy with shape-matched bright
  nuisances passes synthetic gate for raw arm (macro AP .9305, strict peak
  .9524, specificity 12/13/12 of14 event/clean-singleton units across three
  held-out generated variants). No physical temperature or material truth.
- Final cold-directed hard-clean local-cell reweighting added to anchored
  loss (not MIL or original focal/ViCo equation). Frozen patch-projection
  arm passes synthetic gate (macro AP .8834, peak .8690); both raw and
  patch models unchanged receptive-field control, exact restoration.
  Some real dark regions in cold10, cold19, cold56, cold77 get stronger
  genuine direct scores, but other regions still respond and cold13/
  bright traces are imperfect. **Localization remains unvalidated.**
- Source-level alerts at unmodified training-clean q95 source-max
  threshold: best-sensitivity hard-clean patch 7/8 selection cold,1/8
  selection clean false alert; additional original80 and known cold-event
  excluded52 files 14/14 cold (both views of all seven events), **20/38
  clean false alerts**. Additional max-score AUC .8891, no independent
  scene or material claim. Cold-directed raw: 3/8 selection cold,
  0/8 clean; additional5/14 cold and3/38 clean. The high-sensitivity
  candidate is not a reliable operational detector; preserve both
  controls. No threshold or generator tuned from actual real regions.
  Bright/dark contrast assumption is hypothesis on rendered MP4s.
- [All visual comparisons](../../reports/experiments/spill_local_counterfactual_comparison_20261204/comparisons/known_failures_tubelet4.png)
  and full galleries in linked report. Generated-support AP and pointing
  are NOT real-liquid spatial metrics. The original global model class
  recognition is still16/16 and not spatially grounded.

New full suite (including isolated folder) 310 passed,4 skipped,1 existing
warning. This final bounded series preserves earlier negative controls;
do not reproduce expensive runs merely to change colors or tune on the
reused examples. Stronger local evidence now available, but genuine
liquid specificity and independent validation remain the next gate.


## Subsequent dual-polarity, depth and context-invariance study

See the [complete windowed-JEPA report](../../reports/experiments/spill_windowed_jepa_comparison_20261204/report.md)
and its [all-head numeric tables](../../reports/experiments/spill_windowed_jepa_comparison_20261204/tables.md).
The owner confirmed bright droplets can occur in the folders named cold.
Both dark and bright **appearance** proxies are retained. No physical
temperature label, real spill mask or matched dry/spill reference was
verified from the existing MP4s.

Six opt-in arms on the grouped 80 sources (52 local fit,12 clean
calibration,16 selection), same 100 updates and actual H100 allocation:
frozen 7 readouts, last4, full24, official frozen V-JEPA2.1 ViT-B, full24
four-depth local supervision and a frozen unchanged-cell consistency
correction. All use independent 64px windows and retain native16px
tokens; the original global four-loss trajectory is byte-unchanged.
Strict system/data/recipe provenance and trainability independently
verified. Full24 really changes all292 encoder tensors; last4 changes
exactly50. Final known-generated dark/bright AP frozen .731/.722,
last4 .713/.672, full .645/.697; V2.1 .947/.849. The early frozen block05
.971/.912 and full-deep block05 .964/.917 recover more local cue information
than their final heads. No dual-polarity proxy gate passes.

Verified residual spreading inside windows motivates the context
consistency term on exact unchanged synthetic cells only. Invariant
multilevel AP .986/.955 vs .948/.902, extra real source alerts 14/14
spill and5/38 clean vs14/14 and8/38; fixed recurrence14/14 and4/38 vs
14/14 and12/38. Patch-only head and external outputs bit-identical:
excellent negative control. However nuisance/contrast gates fail,
small bright cue recovery not uniformly improved, and gap response
magnitudes decrease without eliminating opposite-sign false responses.
This correction is not real-region supervision or a production solution.

The [high-resolution dark](../../reports/experiments/spill_windowed_jepa_invariant_audit_20261204/feedback/cold_folderImage56.png)
and [bright example](../../reports/experiments/spill_windowed_jepa_invariant_audit_20261204/feedback/cold_folderImage62.png)
show partial wall-liquid response in cold56, while person-related structures
still dominate bright responses in cold62. Native score maps are distinct
from attention. The fixed shift sensitivity, all-block propagation and
small-spot controls are reported; no real-mask metrics. BF16 attribution
still fails production/explicit and finite-difference agreement; limited
FP32 alternate-function checks improve numerical parity without certifying
the BF16 decision. V2.1 explicit attention not validated. Original global
semantic separation does not establish physical liquid identity.

Software verification: original+previous experimental suite310 passed,
4 skips; new windowed suite28 passed, including seven context-loss tests.
No change to canonical pipeline, no new annotations, no MIL/decoder.
Preserve failed and successful diagnostic artifacts. Prioritize new
independent material evidence and annotation-free matched acquisition,
not another expensive unfreezing run or prettier map.
