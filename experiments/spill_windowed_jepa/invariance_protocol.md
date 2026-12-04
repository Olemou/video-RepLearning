# Same-window context invariance, predeclared 4 Dec 2026

The paired dark/bright window study demonstrates residual contextual mixing
even after eliminating communication between independent 64px tiles.
The out-of-family generated opposite-sign lobes around a pixel-exact
unchanged central gap increased the frozen block05 score for the
opposite apparent sign in 13/16 dark and 16/16 bright cases. This is not
ground truth on real spill. A separate, mathematical corrective arm tests
whether using the known unmodified support during training helps.

Identical frozen V-JEPA2-L weights, seven independent heads, same initial
seed, same 52/12/16 local-fit/clean-calibration/selection split, same
100-update window/variant recipes, optimizer, gradient clipping and
generated-support gate as frozen. Add weight1 context consistency only:

L_ctx = mean_valid_sources mean_(four variants, both signs, unchanged cells)
    SmoothL1(a_variant[cell] - a_base[cell]; beta=1).

An unchanged cell has exact zero changed-pixel union occupancy in the
corresponding actual generated intervention. Both terms differentiable,
no real spill-region label, no arbitrary real cold negative, no term if
globally zero valid sources. Native patch tokens are a locality control.
No forced saliency-map sparsity, MIL, decoder or manual points. Do not
claim all local contextual modeling is undesirable: this constraint is
only for scores on known unchanged synthetic cells, not an encoder
reconstruction objective, and might sacrifice shape specificity.

Predeclare weight1, architecture, split, fixed contrast baseline and
all original dual proxy and heldout-real metrics. Rerun exactly the
same external52, opposite-lobes and small-spot challenge; separate
threshold fit on original 12 local-heldout clean sources, no test tuning.
An invariance improvement requires lower median absolute unchanged-cell
score change on held-out generated variants, lower magnitude (and number
of increases) in unchanged-gap nuisance, maintained sign-specific local
support AP/peak and no new clean false-alarm cost. Record each separately,
not a posthoc composite. Independent material localization remains
unvalidated even if all proxy diagnostics improve. New output directory
spill_windowed_jepa_invariant_20261204; 100 updates, <=10 extra GPU-min
training and bounded same diagnostic suite. Original global four losses
and checkpoints unchanged.
