# Final bounded clean hard-negative ablation

The cold-directed raw local arm passes the synthetic proxy gate, but its
original train-clean q95 source-max threshold flags only 3/8 cold selection
files. The mean clean cell loss can ignore rare high-score negative cells.
Test a source-balanced hard-negative reweighting of **known clean cells**
only, not positive bags or MIL. Inspired by Lin et al. Focal Loss (ICCV 2017),
but this is a custom detached, normalized hard-negative term, not their
exact focal loss:
  w_p = detach(sigmoid(a_base(p))^2)
  L_hard = mean_clean_sources sum_p w_p softplus(a_base(p)) / sum_p w_p.
All clean cells enter; no top-k, no real cold negative label. Weight 1, added
to the already anchored cold-directed objective. Preserve all other seeds,
data, initial states, budget, synthetic gate and thresholds policy. Compare
to the cold-directed arm by common loss terms, not raw totals of different
objectives. This is the final bounded post-hoc candidate after observing
earlier development diagnostics. Accept only if proxy gate retained and
cold alert increases without >2/8 clean alerts, plus report fixed real maps
and additional52 file diagnostic; neither alert nor synthetic gate is
localization truth. Keep all failed controls. No further real-example
tuning without new independent material evidence.
