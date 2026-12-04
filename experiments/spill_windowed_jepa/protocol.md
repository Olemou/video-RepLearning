# Dual-polarity local attention and fine-tuning audit (4 December 2026)

User requests deeper research, evidence, patches, attention, freezing and
full training; also explicitly retains dark and bright spills. They
clarified the supplied cold folder may contain bright evidence; actual
hot/cold physical temperature labels are unverified. Do not infer hot
from absence of dark, relabel source categories, or use real image
regions as training targets. Original binary spill/no-spill global
four-loss checkpoint stays intact. New dual heads produce dark-contrast
and bright-contrast appearance scores; not physical material labels.

Previous hard-clean patch model has real source max AUC .8891 but
20/38 extra clean false alerts and overlapping clean/cold scores. Correct
optimistic calibration using 12 of original32 training clean sources,
chosen before this training by SHA256('239:clean_calibration:'+id), 20
clean fit +32 cold fit =52. All16 repaired selection IDs unchanged,
additional52 (38 clean,14 cold views from seven events) excluded from
original80 unchanged. Clean scene identities and physical polarity
truth unknown; no independent scene test. Calibrate per-model joint
max over both heads/real tubelets on 12 heldout local-clean files,
threshold maximum (finite marginal 1/13 under exchangeability; not
guaranteed under actual scene shift). Report same-model fit q95 threshold
as diagnostic only, not adopt a threshold from validation/test.

Independent 64x64 observed 2-frame windows, 4x4 native16px tokens;
fixed nonoverlap partition, no cross-window communication. Use canonical
RGB checkpoint normalization on replicated gray; local branch only, no
global pooling or decoder. Patch embedding, block5/11/17/final frozen
probes share same input and equal head capacity (one shared encoder).
Multi-level frozen probe concatenates four levels (extra capacity).
Trainability comparison: identical final-token heads, original ViT-L
pretraining, frozen all / last4+norm / full24+patch+norm, same seeds,
100 updates and identical source window/recipe schedule, head LR1e-3,
trainable encoder LR1e-5, AdamW, WD0, eps1e-12, clip5, BF16 encoder with
FP32 masters. Full local fine-tune, NOT unfreeze immutable global
backbone. Also compare frozen raw + DC-free overlap projection pooled
to 16px grid within same window (architecture differs) and official
V-JEPA2.1 ViT-B frozen dense features if strict official load succeeds
(different architecture/checkpoint, not isolated pretraining effect).
All arms see identical dual-sign generated supports.

For each source/step generate same-shape dark and bright positives,
same geometry regular dark and bright nuisances, unchanged exact base.
One window maximizes actual generated common fractional support,
not real episode score; one independent random real window/tubelet from
same source for clean negatives. Record both windows. Training uses
fractional actual native16 support, no labels on real cold regions.
For each sign two-headed local loss:
rank = softplus(1 - (a_correct_generated - a_base)) on that support;
specificity = softplus(1 - (a_correct_generated - a_regular_nuisance))
on common fractional support; opposite = rank correct vs other-sign
irregular with common support; anchor = softplus(-a_correct_generated);
clean = independent negative-cell softplus on known clean base,
random clean window, and corresponding nuisance support; hard =
detached sigmoid² normalized weighting of known clean base/random cells.
Equal term weights, average over signs, valid-source balanced terms.
No MIL (no positive bag class labels), no manual masks, no real cold
absence targets. Rendered polarity only, no radiometric simulation.
If support missing, count/abstain term, never flip sign.

Evaluate fixed heldout geometry and source-separated 16 selection files,
3 fixed generator seeds, both polarities separately. Native16 strict
AP (fraction>=.5 vs zero) and pointing of paired increase; record
actual support statistics, nuisance/other-sign comparisons, outside-
support same-window propagation; conservative missing-unit accounting.
Report proxy acceptance analogous prior gate, not a real localization
guarantee. Both signs must pass; a dark-only result insufficient.
Train-only fixed scale and joint threshold, all80 real maps for both
heads, no choosing a favorable sign, layer or region from real examples.
Additional files/real bright-vs-dark scope qualitative; actual spill
labels binary only. Check heldout clean alarms, calibration generalization
and same-event alert agreement. Compare fixed tile shifts only as
diagnostic, no best-of-tile selection. Attention audit: actual local-head
target scalar, all-layer capture, production-vs-explicit replay, signed
grad/reversal and known generated support vs rollout (class-agnostic).

Budget ceiling <=90 GPU-min across bounded study, actual allocated H100
one process. Full checkpoints/optimizers in /scratch/olemou/spill_dense_20261204/
with hashes/pointers; reports in new directories, original artifacts
unchanged. Stage frozen/cheap preflight first. No claims of true liquid
identity without independent material evidence.
