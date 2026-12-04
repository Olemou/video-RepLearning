# Opt-in dual-polarity local representation research

This experiment family is not the canonical trajectory pipeline and not
a deployable spill detector. It studies how the published frozen V-JEPA 2
spatial features, intermediate layers, selective/all-block adaptation and
official V-JEPA 2.1 dense-prediction features respond to generated
dark/bright contrast on real thermal videos. The separate original global
four-loss trajectory and its frozen teacher/checkpoint are never updated.

Read [protocol.md](protocol.md), [deep_protocol.md](deep_protocol.md)
and [invariance_protocol.md](invariance_protocol.md).
The consolidated experiment report is
[here](../../reports/experiments/spill_windowed_jepa_comparison_20261204/report.md).
User-confirmed dark and bright appearances are both retained as proxy
targets; the binary corpus directory name does not encode verified
physical polarity.

## Reproduction

The real data, grouped split, immutable processed frames and original
global checkpoint must match their recorded hashes. See each run's
settings, checkpoint reference, source snapshot and the experiment logs.
Large checkpoints, official-model archive and prepared additional cache are
in /scratch/olemou/spill_dense_20261204; these paths are not permanent
storage guarantees. The pinned original encoder lives at the recorded
raw_checkpoint_identity. The official V-JEPA 2.1 archive and upstream
source commit are pinned in model.py.

Use the verified torchgpu Python environment, with the repository root
as CWD, PYTHONPATH=experiments/spill_windowed_jepa:src:scripts,
LD_LIBRARY_PATH=/home/olemou/miniconda3/envs/torchgpu/lib,
OMP_NUM_THREADS=4 and HF_HUB_OFFLINE=1. Start an actual H100 Slurm step
under your current allocation, not a historical job ID. All training
uses one H100, not DDP.

- train.py --preflight --mode frozen --output NEW_PATH checks fixed
  generated support before training.
- train.py --mode frozen|last4|full|full_deep|dense21|invariant
  --output NEW_PATH trains the named local arm (100 updates).
- audit.py --run EXISTING_RUN --output NEW_PATH evaluates the exact
  checkpoint on additional52, numerical local attribution, all-block
  perturbation propagation, fixed tiling shifts and larger content resolution.
- challenge.py --run EXISTING_RUN --output NEW_PATH compares small rendered
  signed spots and contrast-induced response in an unchanged gap.
- numerical_check.py --run FROZEN_RUN --output NEW_PATH compares
  distinct BF16 and FP32 differentiable functions. It does not substitute
  the latter for the stored production decision.
- report.py --output NEW_PATH consolidates the fixed run family.

The additional cache is constructed by evaluate_additional.py; see its
CLI help and the exact command recorded in the experiment log directory.
All figures use a declared fixed scale, native grid, no spatial ROI from
the owner. Direct local logits, gradients and raw attention have different
meanings. Do not interpret them as real liquid segmentation probabilities.

## Tests

Run separately from the previous experimental folder (generic local
module names collide under a single Python process):

    python -m pytest -q -rs experiments/spill_windowed_jepa

Require a real allocated GPU step for training/attribution; CPU tests do
not establish localization. No generated or actual source label is copied
into every patch of a collected positive clip.
