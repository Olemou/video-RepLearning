#!/usr/bin/env python3
"""Render saved event-grouped spatial fields with exact source-frame captions."""
import argparse
import json
from pathlib import Path
import torch
from attribute_grouped_trajectory import BASE, POLICIES, METHODS, digest, render

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spatial",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--only",nargs="*",default=[])
    a=p.parse_args()
    torch.set_num_threads(4)
    meta=json.loads((a.spatial/"metadata.json").read_text())
    if meta["prepared_sha256"]!=digest(BASE/"prepared/prepared.pt"):
        raise RuntimeError("Prepared input mismatch")
    c=torch.load(BASE/"prepared/prepared.pt",map_location="cpu",weights_only=False,mmap=True)
    scales=json.loads((a.spatial/"scales.json").read_text())
    rows=json.loads((a.spatial/"progress.json").read_text())
    a.output.mkdir(parents=True,exist_ok=False)
    records=[]
    for r in rows:
        if a.only and r["id"] not in a.only:continue
        i=r["index"];name=r["id"]
        if name!=c["ids"][i] or r["frame_indices"]!=c["frame_indices"][i].tolist() or len(r["frame_indices"])!=12:
            raise RuntimeError("Frame or source provenance mismatch")
        data={}
        hashes={}
        for policy in POLICIES:
            path=a.spatial/f'{name}_{policy}.pt'
            saved=torch.load(path,map_location="cpu",weights_only=False)
            if saved["diagnostics"]!=r["arms"][policy]:
                raise RuntimeError("Raw field and metadata disagree")
            data[policy]=saved["maps"];hashes[policy]=digest(path)
        dest=a.output/name;dest.mkdir()
        scores={p:r["arms"][p]["production_margin"] for p in POLICIES}
        for t in range(6):
            image=c["pixels"][i,0,2*t+1,:,32:224,:].permute(1,2,0)
            render(dest/f"tubelet_{t+1}.png",image,{p:{k:v[t] for k,v in data[p].items()} for p in POLICIES},scales,
                   f'{name} | {r["split"]} | tubelet {t+1}; source frame {r["frame_indices"][2*t+1]} | timestamp {r["timestamps"][t]:.3f}s',scores)
        records.append(dict(id=name,raw_map_sha256=hashes,source_frame_indices=r["frame_indices"][1::2],
                            timestamps=r["timestamps"]))
    if a.only and set(a.only)!={r["id"] for r in records}:raise RuntimeError("Requested sources not yet completed")
    (a.output/"metadata.json").write_text(json.dumps(dict(prepared_sha256=meta["prepared_sha256"],
         raw_map_metadata_sha256=digest(a.spatial/"metadata.json"),checkpoint_sha256=meta["checkpoint_sha256"],
         scales=scales,records=records,scope="corrected captions; identical native fields, no re-normalization",
         renderer_sha256=digest(Path(__file__)),localization_validated=False),indent=2)+"\n")
if __name__=="__main__":main()
