# Matched positive-anchor correction (2026-12-04)

First pilot held the real inference thresholds fixed and failed the
predeclared synthetic proxy gate. Rank and specificity depend only on
logit differences. For any common bias c:
  L_rank(a+c)=L_rank(a), L_spec(a+c)=L_spec(a);
  L_clean(a+c) decreases as c→-infinity.
Thus absolute proxy score is not identified: suppressing every logit is
rewarded. This was observed before any use of real cold maps: clean loss
almost zero, strongly positive paired difference over both proxy and
nuisance, but all synthetic absolute maps blue. It is a loss defect,
not justification for recoloring.

Test an opt-in positive anchor with the same 80 IDs, all64 training
sources/update, same exact renderer seeds and global model, same
initializations, 100 updates, source-balanced same support, same
predeclared gates/thresholds and real-gallery protocol. Add
 L_anchor = mean_source mean_{actual generated inner cells} softplus(-a_proxy)
and weight 1. This absolute positive label is generated support ONLY;
never labels a real spill video cell. No cold base negative labels.
L_local_anchored = L_rank + L_spec + L_clean + L_anchor.
No other model, renderer, optimizer, data or threshold changes.
Source-level clean absences still only genuine clean inputs. Record
a new output folder and immutable first-arm artifacts.
In addition to the unchanged proxy gates, report absolute positive
inside-score distribution and proxy-versus-nuisance specificity.
Do not compare unanchored/anchored total as same objective; compare
common terms and heldout proxy metrics. Successful synthetic results
are not material truth; if either gate or qualitative real focus
fails, preserve negative result rather than tune on known failures.
