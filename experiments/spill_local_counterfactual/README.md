# Annotation-free finite-local counterfactual research branch

This folder is intentionally isolated from the canonical trajectory
pipeline. It tests local appearance learning with generated interventions,
not annotated real-liquid masks, MIL, or a segmentation decoder.

## Model

The original V-JEPA 2 frozen teacher and causal trajectory retain
\(L_{ViCo} + .1L_{align} + L_{predict} + .1L_{keep}\).
A *separate* local readout processes only observed two-frame grayscale
pairs on a native stride-8 grid. The raw descriptors use finite local
standardization at three scales. The second arm adds a frozen,
DC-free overlap-stride patch projection derived from the actual JEPA
checkpoint, **not** contextual transformer output. Neither local arm
has a global class embedding, temporal clock, spatial global attention,
global normalization, MIL, or decoder. Its score is not an explanation
of the global classifier. The 48px Chebyshev receptive-field bound is
conservative and verified by distant-context controls.

The first local objective:
- paired generated-cue increase, relative to identical base;
- generated cue versus matched nuisance ranking;
- source-balanced known-clean independent cell absences.

The anchored arm adds BCE positive supervision on the actual generated
change support only. The cold-directed arm forces negative display
contrast and includes same-geometry opposite-polarity distractors.
The final hard-clean ablation reweights high-scoring independent
negative cells on known-clean training bases. No actual cold patch is
given either class target. See the four pre-run protocol Markdown files
for the precise formulas, gates, and post-hoc ablation scopes.

## Reproduce on an allocated H100

Run from repository root with the existing torchgpu environment:
```bash
export LD_LIBRARY_PATH=/home/olemou/miniconda3/envs/torchgpu/lib
export PYTHONPATH=src:scripts:experiments/spill_local_counterfactual
export HF_HUB_OFFLINE=1
# Inside an actual single-GPU Slurm step, output path must not exist.
python experiments/spill_local_counterfactual/train.py \
   --output reports/experiments/new_local_example \
   --anchor-positive --polarity-mode cold
```

Add `--hard-clean` only for the explicitly separate final ablation.
Omit both flags for the first unanchored control, and use
`--anchor-positive` alone for the both-polarity anchored arm.
All runs: 100 updates, seed239, exact repaired 80-source split,
64 training, 16 selection. Global teacher cache and split are validated;
no default or original checkpoint is modified. Local 100 update loss
histories, generated recipes, synthetic support metrics, local controls,
all raw real fields, and actual fixed-scale figures are written to new
output. The exact original global-model parameter equality is checked
against the repaired elapsed-clock checkpoint.

Run focused tests:
```bash
python -m pytest -q experiments/spill_local_counterfactual
```

The heldout-family synthetic gates do not imply real-liquid localization.
The only actual real-label evaluation is source-level alert accuracy;
no real spatial ground truth is available. Do not use the real maps as
training targets or choose favorable layers/locations/thresholds. See
the experiment report for the measured results and limitations.


## Completed results (4 December 2026)

[Comparison report](../../reports/experiments/spill_local_counterfactual_comparison_20261204/report.md)
and [real side-by-side maps](../../reports/experiments/spill_local_counterfactual_comparison_20261204/comparisons/known_failures_tubelet4.png).
All four opt-in runs completed100 updates on H100. Cold-directed raw
and hard-clean patch pass the generated-support acceptance gate.
Hard-clean patch improves qualitative dark-region focus and alerts
7/8 cold selection files plus14/14 additional cold files. It also alerts
20/38 additional clean files: **real-liquid localization and operational
generalization are not established**. Do not replace the canonical
pipeline or call these direct scores original model attention.
