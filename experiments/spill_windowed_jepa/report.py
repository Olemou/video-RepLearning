#!/usr/bin/env python3
"""Consolidate measured local-head comparisons and unchanged global artifacts."""
from __future__ import annotations
import argparse,csv,json,shutil,statistics as st
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from train import BASE,EXP,GROUP,overlay,write,digest,tile_masks,font
from model import stitch

MODES=("frozen","last4","full","dense21","full_deep","invariant")
def path(mode,suffix=""):
    return BASE/("spill_windowed_jepa_"+mode+suffix+"_20261204")
def auditpath(mode):
    return path(mode,"_audit_v2" if mode=="frozen" else "_audit")
def rd(p):return json.loads(p.read_text())
def mean(x):return st.mean(x)
def primary(mode):return "dense21_final" if mode=="dense21" else "final"
def figure_path(p):return "../"+str(p.relative_to(BASE))
def f(x):return f"{x:.3f}"
COLORS=("#135eb3","#df7218","#178a55","#bd2b32","#7a3db8","#2c9ea2","#b08317","#444444")
def plot(draw,box,series,title,*,y_top=None,xlabel="Optimizer updates",legend=True,labels=None):
    x,y,x1,y1=box;draw.text((x,y),title,fill="black",font=font(18))
    left,top,right,bottom=x+65,y+40,x1-15,y1-108
    allpoints=[p for _,points in series for p in points]
    xmax=max(p[0] for p in allpoints);ymax=y_top if y_top is not None else max(max(p[1] for p in allpoints)*1.05,1e-8)
    for q in range(5):
        yy=bottom-(bottom-top)*q/4
        draw.line((left,yy,right,yy),fill="#dddddd");draw.text((x+3,yy-8),f"{ymax*q/4:.3g}",fill="black",font=font(12))
    draw.rectangle((left,top,right,bottom),outline="black")
    for i,(name,pts) in enumerate(series):
        co=COLORS[i%len(COLORS)];xy=[(left+(right-left)*p[0]/max(xmax,1),(bottom-(bottom-top)*p[1]/ymax)) for p in pts]
        if len(xy)>1:draw.line(xy,fill=co,width=3)
        for xx,yy in xy:draw.ellipse((xx-3,yy-3,xx+3,yy+3),fill=co)
        if legend:draw.text((x+(i%2)*(x1-x)/2,bottom+32+i//2*17),name,fill=co,font=font(12))
    xticks=labels if labels is not None else [(i*xmax/5,f"{i*xmax/5:g}") for i in range(6)]
    for val,lab in xticks:draw.text((left+(right-left)*val/max(xmax,1)-10,bottom+2),lab,fill="black",font=font(12))
    draw.text((left,bottom+17),xlabel,fill="black",font=font(12))
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir();out=a.output
    global_hash=digest(GROUP/"relative_prefix/checkpoint.pt")
    settings={m:rd(path(m)/"settings.json") for m in MODES}
    results={m:rd(path(m)/"results.json") for m in MODES}
    histories={m:[r for r in rd(path(m)/"history.json") if "selection" in r] for m in MODES}
    assert all(s["global_checkpoint_sha256"]==global_hash for s in settings.values())
    external={m:rd(auditpath(m)/"additional_results.json") for m in MODES}
    resolution={m:rd(auditpath(m)/"resolution_results.json") for m in MODES}
    small={m:rd(path(m,"_challenge")/"results.json") for m in MODES}
    att={m:rd(auditpath(m)/"attention_results.json")["sources"] for m in MODES if (auditpath(m)/"attention_results.json").exists()}
    n=rd(BASE/"spill_windowed_jepa_numerical_20261204/results.json")
    rows=[];ctx={};per_mode={}
    for m in MODES:
        h=histories[m];result=results[m];syn=rd(path(m)/"synthetic_results.json")
        # Evaluate unchanged native-cell changes on ALL generated variants,
        # including those outside chosen training tile. Exact zero occupancy.
        perturb=[torch.load(path(m)/f"synthetic_variant{i}.pt",map_location="cpu",weights_only=True) for i in range(3)]
        for k,g in result["gates"].items():
            c=result["calibration"][k];v=external[m]["joint_max"][k];rec=external[m]["persistent_eval_only"][k];r=resolution[m]["settings"][k]
            fail={}
            for sign in ("dark","bright"):
                fail[sign]={str(i):[reason for reason,ok in {
                    "support":all(syn[str(i)][k][sign]["summary"][t+"_valid_units"]==14 for t in ("paired","shape","opposite")) and syn[str(i)][k][sign]["summary"]["ap_valid_units"]==14,
                    "pair":syn[str(i)][k][sign]["summary"]["paired_positive_units"]>=12,
                    "nuisance":syn[str(i)][k][sign]["summary"]["shape_positive_units"]>=12,
                    "polarity":syn[str(i)][k][sign]["summary"]["opposite_positive_units"]>=12,
                    "2x_prevalence":syn[str(i)][k][sign]["summary"]["ap"]>=2*syn[str(i)][k][sign]["summary"]["prevalence"],
                    "contrast_baseline":syn[str(i)][k][sign]["summary"]["ap"]>syn[str(i)]["contrast"][sign]["summary"]["ap"]}.items() if not ok] for i in range(3)}
            unchanged=[]
            for b in perturb:
                z=b["fields"][k];d=(z[:,1:]-z[:,0:1]).abs()
                # Include unchanged cells only in tiles containing an actual
                # intervention; other tiles are structurally independent.
                t=tile_masks(b["masks"])
                affected=(t>0).any((-2,-1),keepdim=True)
                mask=stitch((affected & (t==0)).float()).bool()
                for j in range(len(mask)):
                    expanded=mask[j,:,None].expand_as(d[j])
                    if expanded.any():unchanged.append(float(d[j][expanded].mean()))
            gap={s:small[m]["opposite_lobes_unchanged_gap"][s][k] for s in ("dark","bright")}
            ctx[(m,k)]=dict(unchanged_abs_score_delta_median=st.median(unchanged),
                             gap_increases={s:gap[s]["increased_count"] for s in gap},
                             gap_signed_delta_median={s:st.median(gap[s]["gap_mean_delta"]) for s in gap},
                             gap_abs_delta_median={s:st.median(abs(x) for x in gap[s]["gap_mean_delta"]) for s in gap})
            row=dict(mode=m,head=k,encoder_trainable=settings[m]["trainable_encoder_parameters"],
                     loss_start=h[0]["selection"][k]["total"],loss_end=h[-1]["selection"][k]["total"],
                     dual_loss_end=h[-1]["selection"][k]["total"]-h[-1]["selection"][k].get("context_invariance",0.),
                     dark_ap=g["dark"]["macro_ap"],bright_ap=g["bright"]["macro_ap"],dark_peak=g["dark"]["macro_peak"],bright_peak=g["bright"]["macro_peak"],
                     gate=g["both_signs_pass"],sel_clean=c["selection_clean_alerts"],sel_spill=c["selection_spill_alerts"],sel_auc=c["selection_auc"],
                     extra_clean=v["clean_alerts"],extra_spill=v["spill_alerts"],extra_auc=v["auc"],groups_all=v["groups_all_observed_alert"],
                     recurring_clean=rec["additional_clean_alerts"],recurring_spill=rec["additional_spill_alerts"],recurring_auc=rec["additional_auc"],
                     high_clean=r["selection_clean_alerts"],high_spill=r["selection_spill_alerts"],high_auc=r["selection_auc"],
                     shift_median=st.median(r["fixed_shift_mean_abs_delta"]),
                     unchanged_abs_delta=ctx[(m,k)]["unchanged_abs_score_delta_median"],
                     gap_dark_increases=gap["dark"]["increased_count"],gap_bright_increases=gap["bright"]["increased_count"],
                     gap_dark_median=ctx[(m,k)]["gap_signed_delta_median"]["dark"],gap_bright_median=ctx[(m,k)]["gap_signed_delta_median"]["bright"],
                     gap_dark_median_abs=ctx[(m,k)]["gap_abs_delta_median"]["dark"],gap_bright_median_abs=ctx[(m,k)]["gap_abs_delta_median"]["bright"],failure_reasons=fail)
            rows.append(row)
        per_mode[m]=dict(run=str(path(m)),checkpoint_sha256=result["checkpoint_sha256"],updates=result["optimizer_updates"],settings=settings[m],
                         checkpoint_replay=rd(auditpath(m)/"checkpoint_replay.json"),elapsed=result["elapsed_seconds"])
    write(out/"summary.json",dict(rows=rows,per_mode=per_mode,global_checkpoint_sha256=global_hash,no_real_localization_validated=True))
    with (out/"metrics.csv").open("w") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    cur=out/"tsne_curves";cur.mkdir()
    for p in (GROUP/"tsne_curves").iterdir():
        if p.is_file():shutil.copyfile(p,cur/("global_"+p.name))
    canvas=Image.new("RGB",(1500,590),"white");d=ImageDraw.Draw(canvas)
    d.text((10,8),"Separate local final-head losses; invariant includes context term; global unchanged",fill="black",font=font(19))
    for j,sp in enumerate(("fit","selection")):
        series=[(m,[(r["update"],r[sp][primary(m)]["total"]) for r in h]) for m,h in histories.items()]
        plot(d,(10+j*750,40,740+j*750,580),series,"Fixed generated "+sp+" total")
    canvas.save(cur/"local_total_curves.png")
    for m,h in histories.items():
        canvas=Image.new("RGB",(1600,850),"white");d=ImageDraw.Draw(canvas)
        terms=["rank","shape","opposite","anchor","clean_base","clean_random","clean_nuisance","hard"]
        d.text((10,8),m+" final head: raw sign-specific fixed generated losses",fill="black",font=font(19))
        for i,term in enumerate(terms):
            series=[(sp+" "+sign,[(r["update"],r[sp][primary(m)][sign+"_"+term]) for r in h]) for sign in ("dark","bright") for sp in ("fit","selection")]
            x=10+(i%4)*400;y=35+(i//4)*405
            plot(d,(x,y,x+385,y+400),series,term+" (raw)")
        canvas.save(cur/f"local_{m}_components.png")
    canvas=Image.new("RGB",(1150,580),"white");d=ImageDraw.Draw(canvas)
    series=[]
    for m,v in att.items():
        va=[r["all_block_feature_change_mass"] for r in v if r["status"]=="measured"]
        series.append((m,[(i,mean(col)) for i,col in enumerate(zip(*va))]))
    plot(d,(15,15,1135,570),series,"Known generated cue: feature-change norm fraction in strict support",y_top=1,
         xlabel="Patch, blocks0..23, norm",labels=[(0,"Patch"),(6,"B5"),(12,"B11"),(18,"B17"),(24,"B23"),(25,"Norm")])
    canvas.save(out/"all_block_propagation.png")
    canvas=Image.new("RGB",(1550,1200),"white");d=ImageDraw.Draw(canvas)
    compare=[("frozen","patch"),("frozen","block05"),("frozen","final"),("last4","final"),("full","final"),("full_deep","final"),("dense21","dense21_final"),("invariant","block05")]
    d.text((10,5),"Known small generated cues: peak overlaps actual changed native cell (/16)",fill="black",font=font(19))
    for i,(sign,res) in enumerate([(s,res) for s in ("dark","bright") for res in ("low","high")]):
        series=[(m+"/"+k,[(j,small[m]["small_cue_resolution"][str(rad)][sign][k][res+"_overlap_hits"]) for j,rad in enumerate((4,8,16,32))]) for m,k in compare]
        x=10+i%2*775;y=40+i//2*575
        plot(d,(x,y,x+760,y+560),series,sign+" "+res+" resolution",y_top=16,xlabel="Generated radius at high resolution",labels=list(enumerate(("4","8","16","32"))))
    canvas.save(out/"small_spot_resolution.png")
    # Fixed same-frame, same-score-scale visual comparison. No selected layers
    # presented as a trained detector; explicitly include final primary arms.
    c=torch.load(EXP/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    scores={m:torch.load(path(m)/"real_native_scores.pt",map_location="cpu",weights_only=True) for m in MODES}
    high={m:torch.load(auditpath(m)/"highres_fields.pt",map_location="cpu",weights_only=True) for m in MODES}
    gdir=out/"comparisons";gdir.mkdir()
    views=[("frozen","patch"),("frozen","block05"),("frozen","block11"),("frozen","final"),("last4","final"),("full","final"),("full_deep","block05"),("full_deep","final"),("dense21","dense21_final"),("invariant","block05"),("invariant","final")]
    for name in ("cold_folderImage10","cold_folderImage13","cold_folderImage56","cold_folderImage62","cold_folderImage63"):
        i=c["ids"].index(name);t=3;im=c["pixels"][i,0,2*t+1,:,32:224,:].permute(1,2,0)
        canvas=Image.new("RGB",(4*256,len(views)*216+36),"white");d=ImageDraw.Draw(canvas)
        d.text((5,4),f"{name} frame {int(c['frame_indices'][i,2*t+1])}: dark and bright proxy scores; fixed sigmoid colors, no true material mask",fill="black")
        for j,(m,k) in enumerate(views):
            z=scores[m][k][i,t];y=32+j*216
            for t1,(caption,field) in enumerate((("Original",None),(m+"/"+k+" dark",z[0]),(m+"/"+k+" bright",z[1]),(m+"/"+k+" joint",z.max(0).values))):
                d.text((t1*256+3,y),caption,fill="black");canvas.paste(Image.fromarray(im.numpy()) if field is None else overlay(im,field.sigmoid(),1.),(t1*256,y+19))
        canvas.save(gdir/(name+".png"))
    # Separate explicit bright-spot resolution and context comparison for all
    # known examples available in high-res diagnostic suite.
    for name in ("cold_folderImage56","cold_folderImage62"):
        i=c["ids"].index(name);im=F.interpolate(c["rgb"][i][7:8].float(),size=(384,512),mode="bilinear",align_corners=False,antialias=True).round().clamp(0,255).mean(1)[0].round().byte()
        im=im[...,None].expand(-1,-1,3).contiguous()
        views2=[("frozen","patch"),("frozen","block05"),("frozen","final"),("full","final"),("dense21","dense21_final"),("full_deep","block05"),("invariant","block05")]
        canvas=Image.new("RGB",(3*512,len(views2)*410+30),"white");d=ImageDraw.Draw(canvas)
        d.text((5,4),name+" 512 content pixels / same frame / fixed sigmoid / direct scores, not attention",fill="black")
        for j,(m,k) in enumerate(views2):
            h=high[m];z=h["fields"][k][h["ids"].index(name),3];y=24+j*410
            for q,(cap,field) in enumerate((("Original",None),(m+"/"+k+" dark",z[0]),(m+"/"+k+" bright",z[1]))):
                d.text((q*512+4,y),cap,fill="black");canvas.paste(Image.fromarray(im.numpy()) if field is None else overlay(im,field.sigmoid(),1.),(q*512,y+19))
        canvas.save(gdir/(name+"_highres.png"))
    # Human-readable measured tables, referenced by main discussion report.
    lines=["# Complete measured tables","", "All AP/peak entries use known generated changes, not real liquid masks. Real scores are source alerts. All thresholds per-model from local-heldout 12 clean files. Selection 8 clean/8 spill; additional 38 clean/14 spill. Every tested head is shown.","",
        "| Mode / head | Dark AP | Bright AP | Dark/bright peak | Both gate | Selection spill/clean | Additional spill/clean | Additional AUC | Persistent spill/clean |","|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['mode']}/{r['head']} | {f(r['dark_ap'])} | {f(r['bright_ap'])} | {f(r['dark_peak'])}/{f(r['bright_peak'])} | {'Pass' if r['gate'] else 'Fail'} | {r['sel_spill']}/{r['sel_clean']} | {r['extra_spill']}/{r['extra_clean']} | {f(r['extra_auc'])} | {r['recurring_spill']}/{r['recurring_clean']} |")
    lines+=["","## Resolution and locality","| Mode/head | 512px selection spill/clean | Highres AUC | Half-window shift median abs delta | Unchanged cells in affected tiles, median mean abs delta | Gap increases dark/bright (/16) | Gap median abs delta dark/bright |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['mode']}/{r['head']} | {r['high_spill']}/{r['high_clean']} | {f(r['high_auc'])} | {f(r['shift_median'])} | {f(r['unchanged_abs_delta'])} | {r['gap_dark_increases']}/{r['gap_bright_increases']} | {f(r['gap_dark_median_abs'])}/{f(r['gap_bright_median_abs'])} |")
    lines+=["","## Gradient and production replay"]
    for m,v in att.items():
        v=[r for r in v if r["status"]=="measured"]
        lines += [f"### {m}: {len(v)} measured conditional generated queries",f"- Exact restoration max error {max(r['restoration_error'] for r in v):.6g}; production repeat/reversal maxima {max(r['gradient_repeat_relative'] for r in v):.6g}/{max(r['gradient_reversal_relative'] for r in v):.6g}.",f"- Explicit max feature/score discrepancy {max(r['explicit_feature_error'] for r in v):.6g}/{max(abs(r['production_score']-r['explicit_score']) for r in v):.6g}. Finite direction relative error median {st.median(abs(r['directional_actual_change']-r['directional_linear_estimate'])/max(abs(r['directional_linear_estimate']),1e-30) for r in v):.3f}.", "| Method | strict peak hits | mean inner mass |","|---|---:|---:|"]
        for k in v[0]["statistics"]:lines.append(f"| {k} | {sum(r['statistics'][k]['peak_hit'] for r in v)}/{len(v)} | {f(mean(r['statistics'][k]['mass'] for r in v))} |")
    (out/"tables.md").write_text("\n".join(lines)+"\n")
    # Keep link and exact runtime provenance for each snapshot.
    shutil.copyfile(__file__,out/"report_source.py")
    print("complete",out)
if __name__=="__main__":main()
