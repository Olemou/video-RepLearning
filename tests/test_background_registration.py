"""Known-translation synthetic instrument controls, not real spill masks."""
import numpy as np
from scipy import ndimage as ndi

from scripts import audit_background_registration as p2b
from scripts import audit_temporal_change_spill as p2


def textured(seed=20):
    rng=np.random.default_rng(seed)
    x=ndi.gaussian_filter(rng.random((192,256)),1.1)
    return (.18+.62*x).astype(np.float32)


def test_translation_with_moving_occluder_and_affine():
    ref=textured(); ctx=p2b.reference_context(ref)
    moving=ndi.shift(ref,(4,-6),order=0,mode='nearest')
    moving[66:121,90:166]=.83  # synthetic large occluder
    moving=.72*moving+.11
    aligned,rec=p2b.register_frame(ctx,moving)
    assert rec['accepted'],rec
    assert rec['shift_yx']==[-4,6]
    assert len(rec['fit_matching_tiles'])>=4 and len(rec['held_matching_tiles'])>=3
    assert not set(rec['fit_matching_tiles'])&set(rec['held_matching_tiles'])
    assert np.isnan(aligned[-1]).all()
    assert np.nanmedian(np.abs(aligned-ref))<.002


def test_textured_unrelated_frames_abstain():
    _,rec=p2b.register_frame(p2b.reference_context(textured()),textured(100))
    assert not rec['accepted']


def test_constant_and_periodic_ambiguous_texture_abstain():
    x=np.ones((192,256),np.float32)*.5
    assert not p2b.register_frame(p2b.reference_context(x),x)[1]['accepted']
    y,x=np.indices((192,256))
    periodic=(.5+.12*np.sin(2*np.pi*x/4)+.1*np.cos(2*np.pi*y/4)).astype(np.float32)
    shifted=ndi.shift(periodic,(4,4),order=0,mode='wrap')
    # Periodic matching is observationally ambiguous: must not choose a
    # unique physical shift from indistinguishable repeated translations.
    assert not p2b.register_frame(p2b.reference_context(periodic),shifted)[1]['accepted']


def test_mixed_inconsistent_translation_and_held_independence():
    ref=textured(); h,w=ref.shape
    left=ndi.shift(ref,(3,-4),order=0,mode='nearest')
    right=ndi.shift(ref,(-4,3),order=0,mode='nearest')
    mixed=left.copy(); mixed[:,w//2:]=right[:,w//2:]
    assert not p2b.register_frame(p2b.reference_context(ref),mixed)[1]['accepted']
    # Every fitting tile supports the same shift, every held tile is replaced
    # with a different field. Candidate fit alone must not suffice.
    mixed=left.copy(); other=textured(77)
    for r,c,ix in p2b.tile_slices(ref.shape):
        if (r+c)%2: mixed[ix]=other[ix]
    assert not p2b.register_frame(p2b.reference_context(ref),mixed)[1]['accepted']


def test_temporal_change_and_framevarying_affine_preserve_result():
    x=textured(); frames=np.repeat(x[None],16,axis=0)
    frames[8:,50:60,70:90]-=.07
    base,_,accepted,recs,_,continuity=p2b.measure(frames)
    assert base['status']=='measured' and accepted.all() and continuity['passed']
    assert np.median(base['score'][50:60,70:90])<-.1
    transformed,_,_=p2.frame_varying_affine(frames)
    field,_,accepted2,recs2,_,_=p2b.measure(transformed)
    check=p2.compare_gain_control(base,field,recs,recs2)
    assert check['status_equal'] and check['frame_acceptance_equal'] and check['accepted_shift_equal']
    assert check['support_agreement']==1 and check['mean_absolute_score_change']<.001
    assert np.array_equal(accepted,accepted2)


def test_unchanged_continuity_and_75_percent_gate():
    x=textured(); frames=np.repeat(x[None],16,axis=0)
    frames[:4]=.5
    result=p2b.measure(frames)
    assert result[0]['status']=='abstain_temporal_support'
    frames=np.repeat(x[None],16,axis=0); frames[4:7]=.5
    result=p2b.measure(frames)
    assert result[0]['status'].startswith('abstain_')
    assert result[-1]['longest_rejected_run']==3
