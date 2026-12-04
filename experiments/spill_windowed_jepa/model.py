"""Strictly independent 64px JEPA windows and dual-polarity native scores."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"experiments/spill_local_counterfactual")]
from vision_model.models.encoder import load_pretrained_encoder
import importlib.util
_spec=importlib.util.spec_from_file_location("legacy_local_features",ROOT/"experiments/spill_local_counterfactual/model.py")
_legacy=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_legacy)
WINDOW=64
PATCH=16
NATIVE=4
THIRD=Path("/scratch/olemou/spill_dense_20261204/third_party")
V21_SHA="848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
V21_COMMIT="204698b45b3712590f06245fbfba32d3be539812"


def tile_images(x,size=WINDOW):
    """[B,C,H,W] -> [B,windows,C,size,size], row major."""
    b,c,h,w=x.shape
    if h%size or w%size:raise ValueError("Need exact whole tiles")
    return x.reshape(b,c,h//size,size,w//size,size).permute(0,2,4,1,3,5).reshape(b,-1,c,size,size)


def tile_masks(x):
    return tile_images(x,size=NATIVE)


def stitch(x,rows=3,cols=4):
    """[B,12,channels,4,4] -> [B,channels,12,16]."""
    b,n,c,h,w=x.shape
    if n!=rows*cols:raise ValueError("Window count mismatch")
    return x.reshape(b,rows,cols,c,h,w).permute(0,3,1,4,2,5).reshape(b,c,rows*h,cols*w)


def normalized_rgb(x):
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None,None]
    return (x[:,None].expand(-1,3,-1,-1,-1)-mean)/std


class LocalHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x):
        if x.shape[1]!=16:raise ValueError("Expected all16 patch tokens")
        return self.net(x.float()).transpose(1,2).reshape(-1,2,4,4)


class RawDC(nn.Module):
    def __init__(self,w,std):
        super().__init__()
        self.features=_legacy.LocalFeatures(w,std)
        self.head=nn.Sequential(nn.Conv2d(12+w.shape[0],32,1),nn.GELU(),
                  nn.Conv2d(32,32,3,padding=1,padding_mode="reflect"),nn.GELU(),
                  nn.Conv2d(32,32,3,padding=1,padding_mode="reflect"),nn.GELU(),nn.Conv2d(32,2,1))
    def forward(self,x):
        with torch.no_grad():_,f=self.features(x.float())
        return F.avg_pool2d(self.head(f),2,2)


class WindowModel(nn.Module):
    def __init__(self,encoder_dir,mode,*,seed=239):
        super().__init__()
        self.mode="frozen" if mode=="invariant" else mode
        mode=self.mode
        if mode=="dense21":
            import subprocess
            from prepare_experiment81 import digest
            src=THIRD/"vjepa2_official";cp=THIRD/"vjepa2_1_vitb_dist_vitG_384.pt"
            if subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()!=V21_COMMIT or digest(cp)!=V21_SHA:
                raise RuntimeError("Official 2.1 provenance mismatch")
            sys.path[:0]=[str(src),str(THIRD/"python_deps")]
            from app.vjepa_2_1.models.vision_transformer import vit_base
            d=torch.load(cp,map_location="cpu",weights_only=True,mmap=True)
            state={k.replace("module.","").replace("backbone.",""):v for k,v in d["ema_encoder"].items()}
            self.encoder=vit_base(img_size=(384,384),patch_size=16,num_frames=64,tubelet_size=2,
                use_sdpa=True,use_SiLU=False,wide_SiLU=True,uniform_power=False,use_rope=True,
                img_temporal_dim_size=1,interpolate_rope=True,n_output_distillation=1)
            self.encoder.load_state_dict(state,strict=True)
            self.encoder.requires_grad_(False)
            torch.manual_seed(seed+1)
            self.heads=nn.ModuleDict({"dense21_final":LocalHead(768)})
            return
        self.encoder=load_pretrained_encoder(encoder_dir,local_files_only=True).encoder
        self.encoder.requires_grad_(False)
        if mode=="last4":
            self.encoder.blocks[20:].requires_grad_(True);self.encoder.norm.requires_grad_(True)
        elif mode in ("full","full_deep"):self.encoder.requires_grad_(True)
        elif mode!="frozen":raise ValueError(mode)
        names=("patch","block05","block11","block17","final","multilevel") if mode=="frozen" else ("block05","block11","block17","final") if mode=="full_deep" else ("final",)
        heads={}
        for name in names:
            torch.manual_seed(seed+1)
            heads[name]=LocalHead(4096 if name=="multilevel" else 1024)
        self.heads=nn.ModuleDict(heads)
        if mode=="frozen":
            torch.manual_seed(seed+1)
            self.rawdc=RawDC(self.encoder.patch_embed.proj.weight.detach(),(.229,.224,.225))

    def forward(self,x):
        if x.ndim!=4 or tuple(x.shape[1:])!=(2,64,64):raise ValueError("Only independent observed2-frame 64px windows")
        dev=x.device
        if self.mode=="dense21":
            with torch.no_grad(),torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=="cuda"):
                z=self.encoder(normalized_rgb(x))
            return {"dense21_final":self.heads["dense21_final"](z)}
        capture=self.mode in ("frozen","full_deep")
        with torch.set_grad_enabled(self.training and self.mode!="frozen" and torch.is_grad_enabled()),torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=="cuda"):
            z=self.encoder.patch_embed(normalized_rgb(x))
            taps={"patch":z} if self.mode=="frozen" else {}
            for i,block in enumerate(self.encoder.blocks):
                z=block(z,frames=1,height=4,width=4)
                if capture and i in (5,11,17):taps[f"block{i:02d}"]=z
            z=self.encoder.norm(z);taps["final"]=z
        if self.mode=="frozen":
            taps["multilevel"]=torch.cat([F.layer_norm(taps[k].float(),(1024,)) for k in ("patch","block05","block11","final")],-1)
        out={k:self.heads[k](v) for k,v in taps.items()}
        if self.mode=="frozen":out["raw_dc"]=self.rawdc(x)
        return out

    def head_parameters(self):
        return [p for n,p in self.named_parameters() if not n.startswith("encoder.") and p.requires_grad]

    def encoder_parameters(self):
        return [p for p in self.encoder.parameters() if p.requires_grad]
