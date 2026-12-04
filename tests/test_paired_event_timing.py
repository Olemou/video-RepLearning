"""Synthetic arithmetic and measurement controls; not liquid data."""
import numpy as np
from scipy import ndimage as ndi

from scripts.audit_paired_event_timing import (
    PAIR_IDS, robust_interval, paired_correlation, permutation_comparison,
    duration_matched_control, profiles, scalar_agreement, resolve_pairs,
)


def test_confirmed_pair_roster():
    assert len(PAIR_IDS)==39
    assert PAIR_IDS[0]==("cold_folderImage2","cold_folderImage3")
    assert PAIR_IDS[-1]==("cold_folderImage78","cold_folderImage79")


def test_framewise_affine_control():
    a=ndi.gaussian_filter(np.random.default_rng(91).uniform(.1,.9,(72,96)),1)
    b=a.copy();b[20:40,20:50]-=.08
    support=np.ones(a.shape,dtype=bool)
    first=robust_interval(a,b,support)
    second=robust_interval(.7*a+.12,.9*b+.03,support)
    assert np.allclose(first,second,atol=1e-10)
    assert first[0]>0 and first[1]>0


def test_correlation_rejects_constant_and_small_support():
    x=np.arange(20,dtype=float)
    assert paired_correlation(x,x)[0]==1
    assert paired_correlation(x,x[::-1])[0]==-1
    assert paired_correlation(x,np.zeros(20))[0] is None
    y=x.copy();y[2:]=np.nan
    assert paired_correlation(x,y)==(None,2)


def test_permutation_and_duration_wrong_partner_controls():
    a=np.eye(4)
    a[3,3]=np.nan
    first=permutation_comparison(a,repeats=20)
    second=permutation_comparison(a,repeats=20)
    assert first==second
    assert first["eligible_events"]==3
    assert first["matched_mean"]==1
    assert first["null_mean"]==0
    duration=duration_matched_control(a,np.array([10,11,30,35]),np.array([10,11,30,35]))
    assert duration["matched_events"]==2 and duration["median_matched_minus_wrong"]==1


def test_registered_abstention_is_not_relaxed():
    pattern=np.zeros((72,96),np.uint8)
    pattern[10:50,10:60]=200
    frames=np.stack([pattern,np.roll(pattern,4,axis=1),pattern,np.roll(pattern,-4,axis=1)])
    data=profiles(frames,dict(status="abstain_scene_continuity"),np.ones(pattern.shape,bool),np.ones(4,bool))
    assert np.isfinite(data["raw"]["rank_p95"]).any()
    assert np.isnan(data["registered"]["rank_p95"]).all()


def test_scalar_agreement_preserves_pair_abstentions():
    pairs=[dict(p2_status=["measured","measured"],p2_q99=[.2,.3],p2_candidate_fraction=[.1,.05]),
          dict(p2_status=["measured","abstain_temporal_support"],p2_q99=[.1,None],p2_candidate_fraction=[0,None]),
          dict(p2_status=["abstain_spatial_support","abstain_temporal_support"],p2_q99=[None,None],p2_candidate_fraction=[None,None])]
    result=scalar_agreement(pairs)
    assert result["both_p2_measured"]==1 and result["one_measured"]==1 and result["neither_measured"]==1
    assert result["scalar_q99_spearman"] is None
    assert result["candidate_agreement"]["both_candidate"]==1

def test_resolve_case_variant_preserves_real_artifact_name():
    original={name:dict(label=1) for pair in PAIR_IDS for name in pair}
    original["cold_folderimage38"]=original.pop("cold_folderImage38")
    pairs=resolve_pairs(original)
    assert len(pairs)==39
    assert ("cold_folderimage38","cold_folderImage39") in pairs
