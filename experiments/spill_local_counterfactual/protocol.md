# Opt-in local counterfactual research branch (2026-12-04)

User: "create another branch or folder and do the new direction you suggested
if that solve the issue . go head". Separate folder; no changes to canonical
encoder, data, original four losses, earlier reports/checkpoints. One allocated
H100 28528429, bounded <=45 GPU-min for this pilot (100 updates). Same repaired
80 IDs, 64 train/16 selection, confirmed cold-event groups not crossed. Clean
scene groups unknown; all data historically exposed. Real masks or matched
dry/spill views unavailable. No manual annotation, MIL, decoder.

Hypothesis: deliberately remove global scene shortcut path from a local scoring
branch, and learn a local material-like appearance prior from paired, generated
signed irregular compact intensity fields. Generated cues are *not physical
liquid simulations* and cannot establish actual liquid identity. Unlike the
earlier square-marker calibrator and unverified real thermal candidate ranking,
all proxy labels are defined by our known intervention; no real cold region is
called positive or negative. Generated proxy and local nuisance use same base,
location/contrast ranges; test unseen shape family and independently seeded
variants, both signs and temporal states. Literature inspiration: CutPaste
(CVPR2021), SimpleNet (CVPR2023), ConST-CL (CVPR2022); not reproduce their exact
loss or claim they prove transfer to thermal liquid.

Architecture: original frozen causal teacher + relative-prefix trajectory
(all four losses), 100 updates on exact old 10-view bank. In parallel two
finite-receptive-field native 8px-stride local scorers: raw standardized local
thermal features vs same features + frozen DC-free overlapping V-JEPA tubelet
projection (no contextual transformer/pos/time tokens). Separate optimizer
and gradient clipping per path, no global pooling, per-image normalization,
attention or decoder in local heads. Local output is evidence of the generated
appearance prior, NOT explanation of the global trajectory decision. Preserve
original global classification; no unvalidated local aggregation into it.
The arithmetic total is L_trajectory + L_local for each disjoint arm; the
global trajectory is shared between arms and independent of them. Do not
describe this as spatial supervision of V-JEPA transformer blocks.

Local objective (source-balanced, all terms equal weight):
L_rank = softplus(1 - (a_proxy - a_base)) on actual >=.5 changed native cells.
L_specificity = softplus(1 - (a_proxy - a_nuisance)) on common >=.5 support
cells; skip/report unsupported sources, not fabricated negatives.
L_clean = softplus(a_base) on training clean only + mean softplus(a_nuisance)
on actual nuisance support of training clean (average the two means).
L_local = L_rank + L_specificity + L_clean. No cold base absence labels.
Strict actual effect supports in proxy training and evaluation, no synthetic
mask for real images. No best-of-seed or selection tuning. AdamW .001, WD0,
clip5,100 updates, seed239; local head separately seeded, fixed train
and heldout-family eval bank every10. Raw contrast baseline fixed. Evaluate
3 independent heldout generated variants per selection source (fixed seeds).
Report native-cell AP (inner >=.5 vs actual-zero; ambiguous boundaries omitted),
paired inside increase, specificity on actual common inner, strict peak of
paired increase, nuisance perturbation magnitude ratios, source and event macro
metrics. Synthetic acceptance: source-event macro paired positive effect and
specificity each >=12/14 units on each heldout variant with full support;
strict peak hit >=70% across units/variants, cell AP >=2x prevalence and above
simple local-contrast baseline, clean heldout alerts <=2/8 at train-clean
source maximum q95. State missing support instead of dropping denominators.
Any gate failure rejects a validated proxy; real maps remain exploratory
even if all pass. No per-image scale/head selection.

All80 real native maps and six tubelets (original 12-frame window) evaluated;
same fixed training-only scales, raw sigmoid is uncalibrated, separate
threshold-excess display. Include clean false alerts and known cold failures.
Independent distant-context invariance probe, no-op replay, exact restoration
on generated inputs. Report real qualitative focus, not real IoU/AP or masks.
No use known failures to tune renderer/loss/threshold. Complete tests and
code/data/model hashes. Do not override earlier experiments if interrupted.
