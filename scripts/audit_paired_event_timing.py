#!/usr/bin/env python3
"""Confirmed two-view event timing audit on saved P2 decoded samples only.

The user confirmed consecutive cold IDs (2,3),...,(78,79) represent the
same spill events. We compare temporal appearance-change profiles across
views at normalized playback phase, never compare pixels across views,
and do not assume exact clock synchronization or verified liquid regions.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy import ndimage as ndi, stats
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SEED = 239
PERMUTATIONS = 1000
PERMUTATION_MAX_ATTEMPTS = 20000
MIN_COMMON_INTERVALS = 12
DURATION_RATIO_LIMIT = 1.25
PAIR_IDS = tuple((f"cold_folderImage{i}", f"cold_folderImage{i+1}") for i in range(2, 79, 2))
GALLERY_IDS = (2, 10, 12, 56)
METRICS = ("rank_p95", "highpass_p95")
MODES = ("raw", "registered")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def json_values(array: np.ndarray) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in array]


def robust_interval(a: np.ndarray, b: np.ndarray, support: np.ndarray) -> tuple[float, float]:
    """Two within-view appearance-change magnitudes; invariant to positive
    affine rendering before quantization/clipping for a fixed pixel support.

    Midranks are computed separately on the same overlap set. Highpass is
    computed on clipped quantile-standardized intensity, with unsupported
    pixels filled by its median and a 5px guard excluded from measurement.
    Neither quantity is specific to thermal material.
    """
    support = support & np.isfinite(a) & np.isfinite(b)
    if support.mean() < .60 or support.sum() < 100:
        return np.nan, np.nan
    qa = np.quantile(a[support], [.05, .95])
    qb = np.quantile(b[support], [.05, .95])
    # Abstain on nearly flat renderings instead of amplifying quantization.
    if min(qa[1]-qa[0], qb[1]-qb[0]) < 1e-4:
        return np.nan, np.nan
    def rank(values):
        return (stats.rankdata(values, method="average") - .5) / len(values)
    ra, rb = rank(a[support]), rank(b[support])
    rank_difference = float(np.quantile(np.abs(ra-rb), .95))

    def highpass(x, q):
        z = np.clip((x-q[0])/(q[1]-q[0]), 0., 1.)
        z = np.where(support, z, np.median(z[support]))
        return z-ndi.gaussian_filter(z, sigma=2.)
    inner = ndi.binary_erosion(support, iterations=5)
    high = float(np.quantile(np.abs(highpass(a, qa)-highpass(b, qb))[inner], .95)) if inner.sum() >= 100 else np.nan
    return rank_difference, high


def replay_registered(gray: np.ndarray, row: dict, p2_valid: np.ndarray,
                      accepted: np.ndarray) -> np.ndarray:
    """Reconstruct saved P2 within-view geometry, not cross-camera alignment."""
    frames = gray.astype(np.float32) / 255.
    aligned = np.full_like(frames, np.nan)
    records = row["frame_records"]
    if len(records) != len(frames) or list(map(bool, accepted)) != [r["accepted"] for r in records]:
        raise ValueError("Saved frame registration records differ from map payload")
    for i, rec in enumerate(records):
        if rec["index_in_sample"] != i:
            raise ValueError("P2 frame record order changed")
        if not rec["accepted"]:
            continue
        shifted = ndi.shift(frames[i], rec["shift_yx"], order=1, mode="constant",
                            cval=np.nan, prefilter=False)
        overlap = ndi.binary_erosion(np.isfinite(shifted), iterations=5) & p2_valid
        aligned[i] = np.where(overlap, rec["gain"] * shifted + rec["offset"], np.nan)
    return aligned


def profiles(gray: np.ndarray, row: dict, p2_valid: np.ndarray,
             accepted: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    n = len(gray)
    result = {mode:{metric: np.full(n-1, np.nan) for metric in METRICS} for mode in MODES}
    raw = gray.astype(np.float32)/255.
    images = {"raw": raw}
    # Never turn an originally abstained source into registered evidence.
    if row["status"] == "measured":
        images["registered"] = replay_registered(gray, row, p2_valid, accepted)
    for mode, stack in images.items():
        for i in range(n-1):
            if mode == "registered" and not (accepted[i] and accepted[i+1]):
                continue
            a, b = stack[i], stack[i+1]
            support = np.isfinite(a) & np.isfinite(b)
            values = robust_interval(a, b, support)
            for metric, value in zip(METRICS, values):
                result[mode][metric][i] = value
    return result


def paired_correlation(a: np.ndarray, b: np.ndarray,
                       min_common: int = MIN_COMMON_INTERVALS) -> tuple[float | None, int]:
    mask = np.isfinite(a) & np.isfinite(b)
    common = int(mask.sum())
    if common < min_common:
        return None, common
    x, y = a[mask], b[mask]
    if np.ptp(x) <= 1e-6 or np.ptp(y) <= 1e-6:
        return None, common
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt(np.dot(rx,rx)*np.dot(ry,ry))
    if d <= 1e-12:
        return None, common
    return float(np.clip(np.dot(rx,ry)/d, -1, 1)), common


def permutation_comparison(matrix: np.ndarray, seed: int = SEED,
                           repeats: int = PERMUTATIONS) -> dict:
    """Odd-view derangements restricted to events with finite paired scores.

    Reject assignments containing missing correlations. This is a descriptive
    wrong-partner control; events are not known independent or exchangeable
    scenes, and rejected assignments can limit comparability.
    """
    keep = np.flatnonzero(np.isfinite(np.diag(matrix)))
    sub = matrix[np.ix_(keep, keep)]
    n = len(sub)
    base = dict(eligible_event_indices=keep.tolist(), eligible_events=n,
                requested_permutations=repeats, seed=seed)
    if n < 2:
        return dict(base, status="abstain_insufficient_events", permutations=0,
                    matched_mean=float(np.diag(sub).mean()) if n else None,
                    null_mean=None, null_q95=None, matched_percentile=None, null_means=[])
    rng = np.random.default_rng(seed)
    index = np.arange(n)
    # Exactly two events have only one derangement. Repeated draws are not
    # independent null observations; retain unique count and all draws.
    null, seen = [], set()
    attempts = 0
    while len(null) < repeats and attempts < PERMUTATION_MAX_ATTEMPTS:
        partner = rng.permutation(n)
        attempts += 1
        if np.any(partner == index):
            continue
        selected = sub[index, partner]
        if np.isfinite(selected).all():
            null.append(float(selected.mean()))
            seen.add(tuple(partner.tolist()))
    matched = float(np.diag(sub).mean())
    return dict(base, status="measured" if null else "abstain_null_support",
                permutations=len(null), unique_assignments=len(seen), attempts=attempts,
                matched_mean=matched, matched_median=float(np.median(np.diag(sub))),
                null_mean=float(np.mean(null)) if null else None,
                null_q95=float(np.quantile(null,.95)) if null else None,
                matched_percentile=float(np.mean(np.asarray(null)<matched)) if null else None,
                null_means=null)


def duration_matched_control(matrix: np.ndarray, even_durations: np.ndarray,
                             odd_durations: np.ndarray) -> dict:
    """Row-wise near-duration alternative odd partners (not a permutation)."""
    rows = []
    eligible = np.isfinite(np.diag(matrix))
    for i, d in enumerate(even_durations):
        ratios = np.maximum(d, odd_durations)/np.minimum(d, odd_durations)
        acceptable = (ratios <= DURATION_RATIO_LIMIT) & np.isfinite(matrix[i]) & eligible
        acceptable[i] = False
        if not np.isfinite(matrix[i,i]) or ratios[i] > DURATION_RATIO_LIMIT or not acceptable.any():
            continue
        alternative = float(np.median(matrix[i,acceptable]))
        rows.append(dict(event_index=i, matched=float(matrix[i,i]), wrong_partner_median=alternative,
                         difference=float(matrix[i,i]-alternative), alternatives=int(acceptable.sum())))
    return dict(duration_ratio_limit=DURATION_RATIO_LIMIT, matched_events=len(rows), rows=rows,
                median_matched_minus_wrong=float(np.median([r["difference"] for r in rows])) if rows else None)


def resolve_pairs(source_rows: dict) -> tuple[tuple[str,str], ...]:
    by_lower = {}
    for name,row in source_rows.items():
        if row["label"] != 1:
            continue
        key = name.casefold()
        if key in by_lower:
            raise ValueError("Ambiguous case-insensitive cold IDs")
        by_lower[key] = name
    expected = {name.casefold() for pair in PAIR_IDS for name in pair}
    if expected != set(by_lower):
        raise ValueError("Confirmed pair roster differs from saved cold IDs")
    return tuple((by_lower[a.casefold()],by_lower[b.casefold()]) for a,b in PAIR_IDS)


def compute_pair_results(source_profiles: dict, source_rows: dict, pair_ids: tuple) -> tuple[dict, list[dict]]:
    pairs = []
    duration_even, duration_odd = [], []
    n = len(pair_ids)
    for even, odd in pair_ids:
        a,b = source_rows[even],source_rows[odd]
        da, db = float(a["duration_seconds"]), float(b["duration_seconds"])
        duration_even.append(da); duration_odd.append(db)
        pairs.append(dict(even=even, odd=odd, split_roles=[a["split"],b["split"]],
                          source_sha256=[a["sha256"],b["sha256"]],
                          duration_seconds=[da,db], absolute_frame_count_difference=abs(a["num_frames"]-b["num_frames"]),
                          duration_ratio=max(da,db)/min(da,db),
                          p2_status=[a["status"],b["status"]],
                          p2_q99=[a["q99_abs_change"],b["q99_abs_change"]],
                          p2_candidate_fraction=[a.get("excess_candidate_pixel_fraction"),b.get("excess_candidate_pixel_fraction")],
                          profiles={}))
    results = {}
    for mode in MODES:
        results[mode] = {}
        for metric in METRICS:
            matrix = np.full((n,n), np.nan)
            for i,(even,_) in enumerate(pair_ids):
                for j,(_,odd) in enumerate(pair_ids):
                    corr, count = paired_correlation(source_profiles[even][mode][metric], source_profiles[odd][mode][metric])
                    if corr is not None:
                        matrix[i,j] = corr
                    if i == j:
                        pairs[i]["profiles"].setdefault(mode,{})[metric] = dict(correlation=corr, common_intervals=count)
            results[mode][metric] = dict(permutation=permutation_comparison(matrix),
                 duration_matched_wrong_partners=duration_matched_control(matrix,np.asarray(duration_even),np.asarray(duration_odd)),
                 correlation_matrix=[json_values(row) for row in matrix])
    return results,pairs


def scalar_agreement(pairs: list[dict]) -> dict:
    both = [r for r in pairs if r["p2_status"] == ["measured","measured"]]
    q = np.asarray([r["p2_q99"] for r in both],dtype=np.float64).reshape(-1,2)
    corr,common = paired_correlation(q[:,0],q[:,1],min_common=3)
    candidates = [r for r in both if all(v is not None for v in r["p2_candidate_fraction"])]
    table = {"both_candidate":0, "neither_candidate":0, "only_even":0, "only_odd":0}
    for row in candidates:
        a,b = [v>0 for v in row["p2_candidate_fraction"]]
        key = "both_candidate" if a and b else "neither_candidate" if not a and not b else "only_even" if a else "only_odd"
        table[key]+=1
    return dict(total_confirmed_pairs=len(pairs),both_p2_measured=len(both),
                one_measured=sum(r["p2_status"].count("measured")==1 for r in pairs),
                neither_measured=sum(r["p2_status"].count("measured")==0 for r in pairs),
                scalar_q99_spearman=corr, scalar_q99_common=common,
                median_absolute_q99_difference=float(np.median(np.abs(q[:,0]-q[:,1]))) if len(q) else None,
                candidate_agreement=table, calibrated_pairs=len(candidates))


def draw_profile(canvas: Image.Image, top: int, arrays: list[np.ndarray],
                 title: str, y_max: float, left: int=65, right: int=950) -> None:
    draw = ImageDraw.Draw(canvas)
    h=130
    draw.text((4,top),title,fill="black")
    y0,y1=top+25,top+25+h
    draw.line((left,y0,left,y1,right,y1),fill="black",width=1)
    draw.text((4,y0),f"{y_max:g}",fill="black")
    draw.text((4,y1),"0",fill="black")
    colors=((36,100,215),(205,85,25))
    for values,color,name in zip(arrays,colors,("even","odd")):
        valid=np.isfinite(values)
        xpos=left+(right-left)*(np.arange(len(values))+.5)/len(values)
        ypos=y1-h*np.clip(values/y_max,0,1)
        for i in range(len(values)):
            if not valid[i]:
                continue
            x,y=int(xpos[i]),int(ypos[i])
            draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
            if values[i]>y_max:
                draw.line((x,y,x,y+8),fill=color,width=2)
            if i>0 and valid[i-1]:
                draw.line((int(xpos[i-1]),int(ypos[i-1]),x,y),fill=color,width=2)
        draw.text((right+8,y0+(0 if name=="even" else 16)),name,fill=color)
    draw.text((left,y1+6),"0",fill="black")
    draw.text((right-6,y1+6),"1",fill="black")
    draw.text((left+130,y1+6),"Normalized playback phase (not physical capture time)",fill="black")


def change_panel(data, row, scale):
    gray=data["sampled_gray"]
    if row["status"] != "measured" or scale is None:
        img=Image.new("RGB",(gray.shape[2],gray.shape[1]),(52,52,52))
        ImageDraw.Draw(img).text((5,5),"P2 abstained / no scale",fill="white")
        return img
    score,valid = data["score"],data["valid"]
    mag=np.clip(np.abs(score)/scale,0,1)
    rgb=np.full((*score.shape,3),105.)
    rgb[...,0]+=np.where(score>0,150*mag,-80*mag)
    rgb[...,2]+=np.where(score<0,150*mag,-80*mag)
    rgb[...,1]-=50*mag
    return Image.fromarray(np.clip(np.where(valid[...,None],rgb,50),0,255).astype(np.uint8))


def render_pair(output: Path, p2: Path, pair: dict, source_rows: dict, source_profiles: dict,
                calibration: dict, highpass_max: float) -> Path:
    names = [pair["even"],pair["odd"]]
    size=(1050,1270)
    canvas=Image.new("RGB",size,"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((5,5),f"Confirmed same event: {names[0]} / {names[1]} | appearance-change timing only",fill="black")
    draw.text((5,24),f"Playback duration {pair['duration_seconds']} s | frame-count difference {pair['absolute_frame_count_difference']}",fill="black")
    draw.text((5,43),"No cross-view pixel alignment, no known liquid reference, no physical capture synchronization claim.",fill="black")
    for v,name in enumerate(names):
        row=source_rows[name]
        data=np.load(p2/"maps"/f"{name}.npz")
        gray=data["sampled_gray"]
        y=68+v*235
        draw.text((5,y),f"{name} | {row['split']} | P2 {row['status']} | accepted {row['accepted_frames']}/{len(gray)}",fill="black")
        chosen=np.rint(np.linspace(0,len(gray)-1,6)).astype(int)
        for k,i in enumerate(chosen):
            x=5+(k%3)*176
            yy=y+18+(k//3)*105
            img=Image.fromarray(gray[i]).convert("RGB").resize((132,99))
            canvas.paste(img,(x,yy))
            draw.text((x+134,yy+3),f"{row['source_frame_indices'][i]}",fill="black")
        canvas.paste(change_panel(data,row,calibration.get("display_scale")),(585,y+18))
        draw.text((850,y+25),"Actual P2 signed",fill="black")
        draw.text((850,y+43),"change (if measured)",fill="black")
        draw.text((850,y+61),"Not liquid truth",fill="black")
        draw.text((850,y+79),f"Scale {calibration.get('display_scale')}",fill="black")
        data.close()
    for k,(mode,metric) in enumerate([(m,k) for m in MODES for k in METRICS]):
        stats_=pair["profiles"][mode][metric]
        corr=stats_["correlation"]
        corr_label="abstain" if corr is None else f"rho={corr:.3f}"
        draw_profile(canvas,550+k*177,[source_profiles[n][mode][metric] for n in names],
                     f"{mode} / {metric} appearance-change magnitude | {corr_label} | common {stats_['common_intervals']}",
                     1.0 if metric=="rank_p95" else highpass_max)
    path=output/"figures"/f"{names[0]}__{names[1]}.png"
    canvas.save(path)
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--p2",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    started=time.monotonic()
    if not (a.p2/"results.json").is_file() or (a.p2/"incomplete.json").exists():
        raise RuntimeError("P2 must be completed; do not read partial results")
    p2result=json.loads((a.p2/"results.json").read_text())
    source_rows={r["video_id"]:r for r in p2result["sources"]}
    if len(source_rows)!=p2result["settings"]["source_count"]:
        raise ValueError("P2 incomplete/duplicate sources")
    pair_ids=resolve_pairs(source_rows)
    expected={name for pair in pair_ids for name in pair}
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"figures").mkdir()
    source_profiles={}
    provenance=[]
    for name in sorted(expected):
        row=source_rows[name]
        path=a.p2/"maps"/f"{name}.npz"
        with np.load(path,allow_pickle=False) as data:
            gray=data["sampled_gray"]
            if len(gray)!=len(row["source_frame_indices"]):
                raise ValueError("P2 sample count mismatch")
            source_profiles[name]=profiles(gray,row,data["valid"],data["accepted"])
        indices=np.asarray(row["source_frame_indices"],dtype=float)
        phase=(indices[:-1]+indices[1:])/(2*(row["num_frames"]-1))
        provenance.append(dict(id=name,source_sha256=row["sha256"],map_sha256=sha256(path),
                               sample_indices=row["source_frame_indices"],interval_playback_phase=phase.tolist()))
        print(json.dumps(dict(source=name,p2_status=row["status"],completed=len(provenance))),flush=True)
    metrics,pairs=compute_pair_results(source_profiles,source_rows,pair_ids)
    scalar=scalar_agreement(pairs)
    # Bound the heatmap using P2's existing training-only scale. Curves use a
    # fixed source-training upper axis, disclosed in settings; high values
    # clipped in the image are retained in raw profiles.
    training_values=np.concatenate([source_profiles[name]["raw"]["highpass_p95"] for name in expected
                                    if source_rows[name]["split"]=="train"])
    highpass_max=max(.05,float(np.quantile(training_values[np.isfinite(training_values)],.99))) if np.isfinite(training_values).any() else 2.
    settings=dict(scope="paired-event appearance-change timing; not physical temperature or liquid",
                  pair_provenance="User confirmed consecutive cold pairs in current interaction; exact synchronization not verified",
                  p2_path=str(a.p2),p2_results_sha256=sha256(a.p2/"results.json"),
                  p2_settings=p2result["settings"],source_provenance=provenance,
                  code_sha256=sha256(Path(__file__)),commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                  command=sys.argv,host=os.uname().nodename,seed=SEED,permutations=PERMUTATIONS,
                  min_common_intervals=MIN_COMMON_INTERVALS,duration_ratio_limit=DURATION_RATIO_LIMIT,
                  highpass_plot_scale=highpass_max,highpass_plot_scale_policy="cold training source raw q99; clipped only in figures",
                  limitations=["Distinct views; no cross-view pixel correspondence",
                               "Normalized playback phase ≠ physical capture synchronization",
                               "Raw view differencing also responds to camera motion and actor activity",
                               "Registered mode requires measured P2 status; original abstentions retained",
                               "Association can reflect shared actor/camera/scene dynamics, not liquid material",
                               "Wrong-partner permutation is descriptive: independent, exchangeable scenes not established",
                               "Multiple map/metric comparisons exploratory; no p-value claimed"])
    figures=[]
    for pair in pairs:
        if pair["even"].casefold() in {f"cold_folderImage{i}".casefold() for i in GALLERY_IDS}:
            figures.append(render_pair(a.output,a.p2,pair,source_rows,source_profiles,p2result["calibration"],highpass_max))
    (a.output/"figures/index.html").write_text("<html><h1>Paired event appearance-change timing</h1><ul>"+
        "".join(f'<li><a href="{html.escape(path.name)}">{html.escape(path.stem)}</a></li>' for path in figures)+"</ul></html>\n")
    serialized={name:{mode:{metric:json_values(values) for metric,values in fields.items()}
                      for mode,fields in modes.items()} for name,modes in source_profiles.items()}
    (a.output/"results.json").write_text(json.dumps(dict(settings=settings,pairs=pairs,scalar_agreement=scalar,
        metrics=metrics,source_profiles=serialized,elapsed_seconds=time.monotonic()-started,
        model_updates=0,manual_annotations=0,localization_validated=False),indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(scalar_agreement=scalar,elapsed_seconds=time.monotonic()-started,
        paired_controls={mode:{metric:{k:v for k,v in value["permutation"].items() if k!="null_means"}
                               for metric,value in fields.items()} for mode,fields in metrics.items()})),flush=True)


if __name__ == "__main__":
    main()
