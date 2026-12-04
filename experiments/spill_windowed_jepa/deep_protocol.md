# Deep local supervision ablation, not V-JEPA2.1 pretraining

The V-JEPA2.1 original paper specifically motivates early/intermediate
spatial supervision. The initial windowed study tests final-only local
fine-tuning and frozen intermediate probes. To isolate a new training
hypothesis, predeclare an additional full24 arm with identical final-head
architecture/init, input/source/dual-generator recipes, LR, optimizer
updates, calibration and evaluation. Add identical independent local
dual heads after blocks5,11,17 and final norm. Train all24 encoder blocks,
patch projection and norm, with arithmetic mean of their four
source-balanced local objectives (equal weights). Do not sum four
unscaled losses or change original global four-loss model. This is
a new task-specific generated-supervision experiment, not the published
dense JEPA predictor/context target formulation. Evaluate the final head
as the primary match to final-only full fine-tuning; all auxiliary scores
also reported. Same no-manual-annotation, no MIL/decoder, no physical
polarity labels. Predeclared before reading full final-only metrics.
No real example selects a layer or threshold.
