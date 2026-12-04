#!/usr/bin/env python3
"""Consolidate the completed local experiments; no model fitting or map tuning."""
import argparse,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image,ImageDraw
from sklearn.metrics import roc_auc_score
from train import ROOT,EXP,GROUP,ARMS,digest,write,image_overlay

BASE=ROOT/"reports/experiments"
RUNS={"unanchored":BASE/"spill_local_counterfactual_20261204",
      "anchored":BASE/"spill_local_counterfactual_anchored_20261204",
      "cold_directed":BASE/"spill_local_counterfactual_cold_20261204",
      "hard_clean":BASE/"spill_local_counterfactual_hard_clean_20261204"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    c=torch.load(EXP/"prepared/prepared.pt",weights_only=False,map_location="cpu",mmap=True)
    split=json.loads((GROUP/"split.json").read_text())
    ids=c["ids"];y=c["labels"];sel=[ids.index(i) for i in split["selection_ids"]]
    label=y[sel].tolist()
    result={};fields={};cal={};digests={}
    for k,run in RUNS.items():
        r=json.loads((run/"results.json").read_text());syn=json.loads((run/"synthetic_results.json").read_text())
        s=json.loads((run/"settings.json").read_text());h=json.loads((run/"history.json").read_text())
        if digest(run/"checkpoint.pt")!=r["checkpoint_sha256"] or s["grouped_split_sha256"]!=digest(GROUP/"split.json"):
            raise RuntimeError("Checkpoint/split provenance mismatch")
        if r["global_vs_prior_max_difference"]!=0.:raise RuntimeError("Global reference changed")
        digests[k]=r["checkpoint_sha256"]
        fields[k]=torch.load(run/"real_native_scores.pt",map_location="cpu",weights_only=True)
        cal[k]=r["calibration"]
        rows={}
        for arm in (*ARMS,"contrast"):
            parts=[v[arm]["summary"] for v in syn.values()]
            sources=[x for v in syn.values() for x in v[arm]["sources"]]
            maxs=cal[k][arm]["all_source_maxima"]
            selected_score=[maxs[i] for i in sel]
            alert=[v>cal[k][arm]["threshold"] for v in selected_score]
            groups={}
            for i,v in zip(sel,alert):
                if y[i]:
                    group=split["sources"][i]["group"];groups.setdefault(group,[]).append(v)
            stats=dict(macro_ap=sum(x["macro_cell_ap"] for x in parts)/len(parts),macro_peak_rate=sum(x["strict_peak_rate"] for x in parts)/len(parts),
                 specificity_units_by_variant=[x["specificity_units"] for x in parts],
                 positive_units_by_variant=[x["positive_units"] for x in parts],threshold=cal[k][arm]["threshold"],
                 clean_select_alert=cal[k][arm]["selection_clean_alerts"],cold_select_alert=cal[k][arm]["selection_cold_alerts"],
                 source_alert_accuracy=sum(bool(yi)==v for yi,v in zip(label,alert))/len(label),source_max_auc=float(roc_auc_score(label,selected_score)),
                 selection_cold_groups_any_alert=sum(any(v) for v in groups.values()),selection_cold_groups_all_observed_alert=sum(all(v) for v in groups.values()),
                 actual_sign_counts={str(sign):sum(x.get("proxy_sign",0)==sign for x in sources) for sign in (-1,1)},
                 evolving=sum(bool(x.get("evolves",False)) for x in sources),
                 static=sum(not bool(x.get("evolves",False)) for x in sources),
                 mean_support_iou=sum(x["support_iou"] for x in sources)/len(sources),
                 mean_l1_proxy=sum(x["proxy_change_mean_l1"] for x in sources)/len(sources),
                 mean_l1_nuisance=sum(x["nuisance_change_mean_l1"] for x in sources)/len(sources))
            if arm in ARMS:
                stats.update(proxy_gate=r["gates"][arm]["proxy_gate_passed"],locality=r["locality_controls"][arm],
                    initial_selection_local=h[0]["local_eval"][arm]["selection"]["total"],
                    final_selection_local=r["final_local"][arm]["selection"])
                if "proxy_inside_mean_logit" in sources[0]:
                    stats["mean_proxy_inside_logit"]=sum(x["proxy_inside_mean_logit"] for x in sources)/len(sources)
            rows[arm]=stats
        result[k]=dict(arms=rows,global_selection=r["final_global"]["selection"],
                            optimizer_updates=r["optimizer_updates"],gpu=s["gpu"],job=s["job"],step=s["step"])
    for name,folder in (("prior_three","spill_local_counterfactual_excluded_20261204"),("hard_only","spill_local_counterfactual_hard_clean_excluded_20261204")):
        j=json.loads((BASE/folder/"results.json").read_text())
        for run,v in j["checkpoint_sha256"].items():
            if v!=digests[run]:raise RuntimeError("External probe used another checkpoint")
        result[name]=j["summary"]

    scale=json.loads((GROUP/"spatial/scales.json").read_text())["final_Agrad"]
    maps_run=a.output/"comparisons";maps_run.mkdir()
    rows=[i for i in sel if int(y[i])==1]+[i for i in sel if int(y[i])==0]
    known=[ids.index(i) for i in ("cold_folderImage56","cold_folderImage10","cold_folderImage13") if ids.index(i) not in rows]
    def sheet(inds,path,t):
        canvas=Image.new("RGB",(6*256,64+212*len(inds)),"white")
        d=ImageDraw.Draw(canvas)
        d.text((4,3),"Real maps | original global model versus disjoint local scores | fixed scales | not true spill masks",fill="black")
        d.text((4,24),"Native positive attention x gradient is conditional BF16. Local scores are synthetic prior, not classifier attribution.",fill="black")
        d.text((4,44),"Blue is low displayed value, not verified dry. All images share fixed score scales; no region selection.",fill="black")
        for r,i in enumerate(inds):
            name=ids[i];b=64+r*212
            im=c["pixels"][i,0,2*t+1,:,32:224,:].permute(1,2,0)
            d.text((3,b),f"{name} {'selection' if i in sel else 'train'}",fill="black")
            canvas.paste(Image.fromarray(im.numpy()),(0,b+20))
            old_file=GROUP/"spatial"/f"{name}_relative_prefix.pt"
            old=torch.load(old_file,map_location="cpu",weights_only=False)["maps"]["final_Agrad"][t,2:14]
            raw_field=fields["cold_directed"]["raw"][i,t]
            patch=fields["hard_clean"]["raw_patch"][i,t]
            th=(patch-cal["hard_clean"]["raw_patch"]["threshold"]).clamp_min(0)
            examples=[(old,scale,"Original final A*grad"),(raw_field.sigmoid(),1.,"Cold-directed raw"),
                      (fields["cold_directed"]["raw_patch"][i,t].sigmoid(),1.,"Cold-directed patch"),
                      (patch.sigmoid(),1.,"Hard-clean patch"),(th,4.,"Hard-clean fixed excess")]
            for col,(z,k,title) in enumerate(examples,1):
                d.text((col*256+3,b),title,fill="black")
                canvas.paste(image_overlay(im,z,k),(col*256,b+20))
        canvas.save(path)
    sheet(rows[:8],maps_run/"cold_selection_tubelet4.png",3)
    sheet(rows[8:],maps_run/"clean_selection_tubelet4.png",3)
    sheet([ids.index(i) for i in ("cold_folderImage10","cold_folderImage13","cold_folderImage56")],maps_run/"known_failures_tubelet4.png",3)
    for i in rows+known:
        sheet([i],maps_run/f"{ids[i]}_tubelet4.png",3)
    write(a.output/"summary.json",dict(runs=result,checkpoint_sha256=digests,summary_code_sha256=digest(Path(__file__)),
          manual_annotations=0,real_liquid_localization_validated=False))
if __name__=="__main__":main()
