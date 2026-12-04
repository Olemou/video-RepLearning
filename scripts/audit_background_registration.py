#!/usr/bin/env python3
"""P2b: spatial-consensus registration feasibility, not spill detection.

Reuses exactly P2 decoded samples, temporal change definition, support,
continuity and calibration gates. Changes only how an integer translation
and affine reference rendering are estimated and validated: fixed disjoint
checkerboard fit tiles must agree and separate held tiles independently
corroborate them. No actor-free, dry, or liquid-labeled tile is assumed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
try:
    from scripts import audit_temporal_change_spill as p2
except ModuleNotFoundError:
    import audit_temporal_change_spill as p2

GRID = 4
MIN_FIT = 4
MIN_HELD = 3
MIN_FIT_AXIS = 3
MIN_HELD_AXIS = 2
MIN_PHASE = .07
MIN_RATIO = 1.20
MIN_TEXTURE_FRACTION = .015
MIN_LOCAL_NCC = .50
MIN_LOCAL_NCC_GAP = .05
TILE_MARGIN = p2.MAX_SHIFT + 2


def tile_slices(shape):
    h, w = shape
    if h % GRID or w % GRID or min(h, w) // GRID <= 2 * TILE_MARGIN + 8:
        raise ValueError("Image must support fixed 4x4 non-overlapping tiles with interior margins")
    return [(r, c, (slice(r*h//GRID, (r+1)*h//GRID), slice(c*w//GRID, (c+1)*w//GRID)))
            for r in range(GRID) for c in range(GRID)]


def _tiles(x):
    h, w = x.shape
    return x.reshape(GRID, h//GRID, GRID, w//GRID).transpose(0, 2, 1, 3).reshape(GRID**2, h//GRID, w//GRID)


def reference_context(reference):
    slices = tile_slices(reference.shape)
    span = float(np.quantile(reference, .95)-np.quantile(reference, .05))
    tiles = _tiles(p2.highpass(reference))
    window = np.outer(np.hanning(tiles.shape[1]), np.hanning(tiles.shape[2])).astype(np.float32)
    return dict(reference=reference, slices=slices, span=span, tiles=tiles, window=window,
                fft=np.fft.fft2(tiles*window, axes=(-2,-1)),
                fit=np.array([(r+c)%2 == 0 for r,c,_ in slices]))


def tile_votes(ctx, moving):
    """Each tile votes independently without neighboring/pair/class data."""
    ref, win = ctx['tiles'], ctx['window']
    mov = _tiles(p2.highpass(moving))
    cross = ctx['fft'] * np.fft.fft2(mov*win, axes=(-2,-1)).conj()
    mag = np.abs(cross)
    mx = mag.max(axis=(-2,-1), keepdims=True)
    norm = np.divide(cross, mag, out=np.zeros_like(cross), where=(mag > mx*1e-8) & (mag > 1e-10))
    corr = np.fft.ifft2(norm, axes=(-2,-1)).real
    n,h,w = corr.shape
    indices = np.arange(n)
    centers = np.argmax(corr.reshape(n,-1), axis=1)
    y,x = centers//w, centers%w
    peaks = corr[indices,y,x]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            corr[indices,(y+dy)%h,(x+dx)%w] = -np.inf
    ratio = peaks/np.maximum(corr.max(axis=(-2,-1)), 1e-8)
    shifts = np.stack((np.where(y<=h//2,y,y-h), np.where(x<=w//2,x,x-w)), axis=1)
    # Independent clipping-free display transformations alter span, so the texture
    # threshold is each image's own q95-q05 fraction, not raw intensity units.
    moving_span = float(np.quantile(moving,.95)-np.quantile(moving,.05))
    textured = ((ref.std(axis=(-2,-1)) >= ctx['span']*MIN_TEXTURE_FRACTION) &
                (mov.std(axis=(-2,-1)) >= moving_span*MIN_TEXTURE_FRACTION) &
                (ctx['span'] > 1e-3) & (moving_span > 1e-3))
    candidates = textured & (peaks >= MIN_PHASE) & (ratio >= MIN_RATIO) & (np.abs(shifts).max(axis=1)<=p2.MAX_SHIFT)
    # Unwindowed normalized correlation across *all* integer shifts on a
    # fixed tile core guards against a window-induced phase peak on periodic
    # patterns. No equally plausible distant alignment may survive.
    ncc = np.zeros(n); gap = np.zeros(n)
    m=TILE_MARGIN
    ids=np.flatnonzero(candidates)
    if len(ids):
        core=ref[ids,m:h-m,m:w-m].astype(np.float64)
        core-=core.mean(axis=(-2,-1),keepdims=True)
        kh,kw=core.shape[-2:]; area=kh*kw
        tile=mov[ids].astype(np.float64)
        dot=fftconvolve(tile,core[:,::-1,::-1],mode='valid',axes=(-2,-1))
        def windowsum(v):
            integ=np.pad(v,((0,0),(1,0),(1,0))).cumsum(1).cumsum(2)
            return integ[:,kh:,kw:]-integ[:,:-kh,kw:]-integ[:,kh:,:-kw]+integ[:,:-kh,:-kw]
        s=windowsum(tile); ss=windowsum(tile**2)-s*s/area
        norm=np.sqrt(np.maximum(0.,ss)*np.sum(core**2,axis=(-2,-1),keepdims=True))
        nc=np.divide(dot,norm,out=np.zeros_like(dot),where=norm>1e-12)
        # Limit alternate-shift comparison to the declared registration domain.
        lo=m-p2.MAX_SHIFT; hi=m+p2.MAX_SHIFT+1
        nc[:,:lo,:]=-np.inf; nc[:,hi:,:]=-np.inf
        nc[:,:,:lo]=-np.inf; nc[:,:,hi:]=-np.inf
        y=m-shifts[ids,0]; x=m-shifts[ids,1]; j=np.arange(len(ids))
        ncc[ids]=nc[j,y,x]
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                nc[j,y+dy,x+dx]=-np.inf
        gap[ids]=ncc[ids]-nc.max(axis=(-2,-1))
    valid = candidates & (ncc>=MIN_LOCAL_NCC) & (gap>=MIN_LOCAL_NCC_GAP)
    return shifts, valid, peaks, ratio, ncc, textured, gap


def _spread(indices, min_axis):
    return (len(set(indices//GRID)) >= min_axis and len(set(indices%GRID)) >= min_axis)


def register_frame(ctx, moving):
    ref=ctx['reference']
    shifts, valid, peaks, ratios, ncc, textured, gap=tile_votes(ctx,moving)
    fit=ctx['fit']
    fit_votes=np.flatnonzero(fit & valid)
    counts=Counter(map(tuple,shifts[fit_votes]))
    top=counts.most_common(2)
    record=dict(accepted=False, status='abstain_fit_consensus', shift_yx=[0,0],
                phase_pass=False, gain=None,offset=None,median_residual_fraction=None,
                held_residual_fraction=None, texture_correlation=None,
                fit_matching_tiles=[],held_matching_tiles=[],
                tile_shift_yx=shifts.tolist(),tile_valid=valid.tolist(),tile_textured=textured.tolist(),
                tile_phase_peak=peaks.tolist(),tile_phase_ratio=ratios.tolist(),tile_ncc=ncc.tolist(),tile_ncc_alt_gap=gap.tolist(),
                fit_votes=int(len(fit_votes)), held_votes=int((~fit&valid).sum()))
    empty=np.full_like(ref,np.nan)
    if not top:
        return empty,record
    candidate,count=top[0]
    supporting=np.flatnonzero(fit&valid & np.all(shifts==candidate,axis=1))
    record.update(shift_yx=list(map(int,candidate)),fit_matching_tiles=supporting.tolist())
    # A tied consensus or minority-compatible translation is insufficient.
    if count < MIN_FIT or count*2 <= len(fit_votes) or not _spread(supporting,MIN_FIT_AXIS):
        return empty,record
    record.update(status='abstain_held_consensus',phase_pass=True)
    held=np.flatnonzero(~fit&valid & np.all(shifts==candidate,axis=1))
    record['held_matching_tiles']=held.tolist()
    if len(held)<MIN_HELD or len(held)*2 <= record['held_votes'] or not _spread(held,MIN_HELD_AXIS):
        return empty,record
    shifted=ndi.shift(moving,candidate,order=0,mode='constant',cval=np.nan,prefilter=False)
    inner=ndi.binary_erosion(np.isfinite(shifted),iterations=5)
    if inner.mean()<p2.MIN_OVERLAP_FRACTION:
        record['status']='abstain_spatial_support'
        return empty,record
    # Fit gain/offset only on matched fit-tile interiors. The disjoint held
    # tiles corroborate photometry. Measurement support still spans all
    # nonwrapped pixels, including occluders; don't mistake it for a mask.
    fit_support=np.zeros(ref.shape,bool); held_support=fit_support.copy()
    def mark(mask,ids):
        for i in ids:
            _,_,(y,x)=ctx['slices'][i]
            mask[y.start+TILE_MARGIN:y.stop-TILE_MARGIN,x.start+TILE_MARGIN:x.stop-TILE_MARGIN]=True
        mask &= inner
    mark(fit_support,supporting); mark(held_support,held)
    gain,offset,fit_error,affine_ok=p2.robust_affine(ref,shifted,fit_support)
    corrected=gain*shifted+offset
    span=ctx['span']
    held_error=float(np.median(np.abs(corrected[held_support]-ref[held_support]))/span)
    global_error=float(np.median(np.abs(corrected[inner]-ref[inner]))/span)
    record.update(gain=gain,offset=offset,median_residual_fraction=global_error,
                  fit_residual_fraction=fit_error if np.isfinite(fit_error) else None,
                  held_residual_fraction=held_error, texture_correlation=float(np.median(ncc[held])),
                  status='abstain_photometry')
    if not (affine_ok and held_error<=p2.MAX_MEDIAN_RESIDUAL_FRACTION and global_error<=p2.MAX_MEDIAN_RESIDUAL_FRACTION):
        return empty,record
    record.update(accepted=True,status='registered')
    return np.where(inner,corrected,np.nan).astype(np.float32),record


def measure(frames):
    frames=np.asarray(frames,np.float32)
    ctx=reference_context(frames[len(frames)//2]); span=ctx['span']
    records=[]; aligned=np.full_like(frames,np.nan)
    for i,frame in enumerate(frames):
        aligned[i],record=register_frame(ctx,frame)
        records.append(dict(index_in_sample=i,**record))
    accepted=np.array([r['accepted'] for r in records],bool)
    field=p2.change_field(aligned,accepted,span)
    continuity=p2.screen_scene_continuity(aligned,accepted,span)
    if field['status']=='measured' and not continuity['passed']:
        field['status']='abstain_scene_continuity'
    return field,aligned,accepted,records,span,continuity


def analyze_source(gray,seed):
    frames=gray.astype(np.float32)/255
    field,aligned,accepted,records,span,continuity=measure(frames)
    rng=np.random.default_rng(seed)
    null_q99=[]; null_orders=[]; null_status=[]
    for _ in range(p2.NULL_REPEATS):
        order=rng.permutation(len(frames)); null=p2.change_field(aligned,accepted,span,order)
        null_orders.append(order.tolist()); null_q99.append(p2.q99(null)); null_status.append(null['status'])
    transformed,_,_,records2,_,_=measure(frames*.7+.1)
    global_control=p2.compare_gain_control(field,transformed,records,records2)
    input2,gains,offsets=p2.frame_varying_affine(frames)
    variable,_,_,records3,_,_=measure(input2)
    variable_control=p2.compare_gain_control(field,variable,records,records3)
    variable_control.update(gains=gains.tolist(),offsets=offsets.tolist())
    q=p2.q99(field); valid_null=[x for x in null_q99 if x is not None]
    rec=dict(status=field['status'],q99_abs_change=q,accepted_frames=int(accepted.sum()),
             frame_records=records,scene_continuity=continuity,frame_counts_interleaved=field['counts'],
             valid_pixel_fraction=float(field['support'].mean()),reference_span=span,
             null_orders=null_orders,null_q99=null_q99,null_status=null_status,
             above_all_valid_nulls=q>max(valid_null) if q is not None and len(valid_null)==p2.NULL_REPEATS else None,
             gain_offset_control=global_control,frame_varying_affine_control=variable_control)
    arrays=dict(score=field['score'], valid=field['support'],delta_a=field['delta_a'],delta_b=field['delta_b'],
                within_noise=field['within_noise'],accepted=accepted,sampled_gray=gray,
                gain_control_score=transformed['score'],gain_control_valid=transformed['support'],
                variable_affine_score=variable['score'],variable_affine_valid=variable['support'])
    return rec,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p2',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=560)
    args=parser.parse_args()
    if not 0<args.max_seconds<=580:
        parser.error('CPU audit limit must be within 580 seconds')
    started=time.monotonic()
    old_file=args.p2/'results.json'; old=json.loads(old_file.read_text())
    sources=old['sources']; ids=[r['video_id'] for r in sources]
    if len(sources)!=old['settings']['source_count'] or len(set(ids))!=len(ids) or len({r['sha256'] for r in sources})!=len(ids):
        raise ValueError('P2 source inventory mismatch/duplication')
    if (old['settings']['samples'],old['settings']['width'],old['settings']['height'])!=(p2.SAMPLES,p2.WIDTH,p2.HEIGHT):
        raise ValueError('Unexpected P2 sampling configuration')
    args.output.mkdir(parents=True,exist_ok=False); (args.output/'maps').mkdir()
    settings=dict(scope='P2b registration feasibility, not localization',source_count=len(ids),
                  grid=GRID,fit_checkerboard_parity=0,min_fit_tiles=MIN_FIT,min_held_tiles=MIN_HELD,
                  min_fit_distinct_rows_columns=MIN_FIT_AXIS,min_held_distinct_rows_columns=MIN_HELD_AXIS,
                  min_local_phase_peak=MIN_PHASE,min_local_phase_ratio=MIN_RATIO,
                  min_local_texture_span_fraction=MIN_TEXTURE_FRACTION,min_local_ncc=MIN_LOCAL_NCC,
                  min_ncc_gap_from_alternative_shift=MIN_LOCAL_NCC_GAP,
                  tile_margin=TILE_MARGIN,exact_integer_consensus=True,strict_majority_of_eligible_each_partition=True,
                  unchanged_gates={k:old['settings'][k] for k in ('min_frame_fraction','min_overlap_fraction','mad_multiplier',
                                      'max_rejected_run','min_pair_texture_correlation','max_pair_residual_fraction','max_median_residual_fraction')},
                  p2_results_sha256=p2.sha256(old_file),p2_code_sha256=p2.sha256(Path(p2.__file__)),
                  code_sha256=p2.sha256(Path(__file__)),command=sys.argv,
                  commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  python=sys.version,numpy=np.__version__,scipy=p2.scipy.__version__,host=os.uname().nodename,
                  allocation=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID'),
                  max_seconds=args.max_seconds,training_updates=0,manual_annotations=0,localization_validated=False,
                  limitations=['No radiometry, dry frame, actor-free tiles or material labels assumed.',
                               'Fixed tile consensus detects consistent translations, not semantic background.',
                               'Large coherent motion, repeated textures, perspective differences, static liquid, non-affine display changes, reflections and sparse sampling remain unresolved.',
                               'Improved registration coverage or a signed apparent-intensity map is not verified localization or a training target.'])
    (args.output/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    rows=[]
    for i,source in enumerate(sources):
        if time.monotonic()-started>args.max_seconds:
            (args.output/'incomplete.json').write_text(json.dumps(dict(processed=len(rows),expected=len(sources),reason='time limit')))
            raise RuntimeError('P2b CPU budget reached; no complete summary')
        path=args.p2/'maps'/f"{source['video_id']}.npz"
        with np.load(path,allow_pickle=False) as data: gray=data['sampled_gray']
        if gray.shape!=(p2.SAMPLES,p2.HEIGHT,p2.WIDTH) or gray.dtype!=np.uint8:
            raise ValueError(f'Unexpected decoded pixels: {path}')
        rec,arrays=analyze_source(gray,p2.SEED+i)
        row=dict({k:source[k] for k in ('video_id','sha256','label','split','source_frame_indices','playback_seconds')},**rec,
                 p2_maps_sha256=p2.sha256(path),p2_status=source['status'],p2_accepted_frames=source['accepted_frames'],
                 p2_q99=source['q99_abs_change'])
        rows.append(row); np.savez_compressed(args.output/'maps'/path.name,**arrays)
        with (args.output/'source_records.jsonl').open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(dict(position=i+1,n=len(ids),id=source['video_id'],old=row['p2_status'],
                              new=row['status'],accepted=row['accepted_frames'],q99=row['q99_abs_change'])),flush=True)
    calibration=p2.calibrate(rows)
    p2.render_gallery(args.output,rows,calibration)
    transitions=Counter(f"{r['p2_status']} -> {r['status']}" for r in rows)
    result=dict(settings=settings,calibration=calibration,sources=rows,summaries=p2.summarize(rows,calibration),
                old_summaries=old['summaries'],transitions=dict(transitions),
                elapsed_seconds=time.monotonic()-started)
    (args.output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('calibration','summaries','transitions','elapsed_seconds')}),flush=True)


if __name__=='__main__':
    main()
