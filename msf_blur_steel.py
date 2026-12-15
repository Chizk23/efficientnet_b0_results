"""MSF-EfficientNet-B0 steel benchmark. Standalone Kaggle notebook source, v1.0.

No training runs on import. Real-data runs never fall back to synthetic data.
"""
# %% Imports and configuration
from __future__ import annotations

import copy
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

_vendor = Path(__file__).resolve().parent / "vendor"
if _vendor.exists(): sys.path.insert(0, str(_vendor))

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score,
    silhouette_score, davies_bouldin_score)
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
IMAGE_SIZE = 224
AUGMENTATIONS = {
    "raw": (0, False, False), "rot_m30": (-30, False, False),
    "rot_p30": (30, False, False), "rot_m15": (-15, False, False),
    "rot_p15": (15, False, False), "rot_90": (90, False, False),
    "rot_180": (180, False, False), "rot_270": (270, False, False),
    "flip_h": (0, True, False), "flip_v": (0, False, True),
    "rot_p15_fliph": (15, True, False), "rot_m15_flipv": (-15, False, True),
    "rot_90_fliph": (90, True, False),
}
ROI_URL = "https://github.com/codebypython/vision-attention-ml/releases/download/v1.0.0/roi224-v1.0.0.zip"


def default_config():
    base = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    return dict(blur_aug=dict(enabled=True,prob=0.5,kinds=["gaussian","defocus"],
        gaussian_sigma=[0.5,3.5],defocus_radius=[1.0,5.0],motion_length=[3,11]),
        model_key="msf_efficientnet_b0_blurAug",msf=dict(indices=[3,5,8],channels=[40,112,1280],projection=96,align=7,fused_channels=256),data_root="", output_dir=str(base / "msf_efficientnet_b0_blurAug_results"),
        support_dir=str(base / "msf_support"), auto_download=False,
        seeds=[42, 123, 2026], epochs=80, batch_size=32, num_workers=0,
        learning_rate=0.001, weight_decay=0.0005, warmup_epochs=5,
        eta_min=0.00001, label_smoothing=0.05, grad_clip_norm=2.0,
        dropout=0.2, stochastic_depth_prob=0.2, input_mode="fusion_3ch",
        pretrained=False, amp=True, require_gpu=True, cache_images=True,
        resume=True, resume_dir="", task="train", max_session_hours=0,
        progressive_stress=True, explainability=True, figures_dpi=300,
        latency_gpu_warmup=100, latency_gpu_runs=300,
        latency_cpu_warmup=10, latency_cpu_runs=50,
        reference_checkpoints_dir="", verify_content_hashes=True,
        strict_official_data=True, allow_test_data=False)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def clean_json(x):
    if isinstance(x, dict): return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean_json(v) for v in x]
    if isinstance(x, (Path, torch.device)): return str(x)
    if isinstance(x, np.ndarray): return clean_json(x.tolist())
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean_json(data), ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def save_table(stem, rows, note=""):
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    save_json(stem.with_suffix(".json"), {"note": note, "rows": rows})
    columns = frame.columns.tolist()
    def fmt(v):
        if v is None or (isinstance(v, float) and not math.isfinite(v)): return "N/A"
        return str(v).replace("|", "/").replace("\n", " ")
    lines = [note, "", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return frame


def save_figure(fig, stem, cfg):
    stem = Path(stem); stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=cfg["figures_dpi"], bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def safe_extract(archive, destination):
    destination = Path(destination).resolve(); destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (destination / info.filename).resolve()
            if not target.is_relative_to(destination): raise ValueError("ZIP contains an unsafe path")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("ZIP symlinks are not accepted")
        z.extractall(destination)


def package_results(output_dir):
    out = Path(output_dir)
    if not out.exists(): return None
    artifacts={str(p.relative_to(out)):sha256_file(p) for p in sorted(out.rglob("*"))
        if p.is_file() and p.name!="ARTIFACTS_SHA256.json" and p.suffix!=".tmp" and "__pycache__" not in p.parts}
    save_json(out/"ARTIFACTS_SHA256.json",artifacts)
    archive = out.parent / (out.name + ".zip")
    tmp = archive.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix != ".tmp" and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(out.parent))
    tmp.replace(archive)
    print(f"ZIP: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")
    return archive

# %% Data discovery, immutable split audit, exact preprocessing
def canonical_manifest_hash(path):
    frame = pd.read_csv(path).fillna("")
    return hashlib.sha256(frame.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def find_data_root(cfg):
    """Accept an extracted Kaggle Dataset or a ZIP; never invent a new split."""
    working = Path(cfg["output_dir"]).parent
    def valid(root):
        return ((root / "data/processed/manifests/train_raw.csv").is_file()
                and (root / "data/processed/roi_224").is_dir())
    if cfg["data_root"]:
        root = Path(cfg["data_root"])
        if root.is_file() and root.suffix.lower() == ".zip":
            dest = working / "steel_prepared_data"; safe_extract(root, dest); root = dest
        if valid(root): return root.resolve()
        nested = sorted(root.rglob("data/processed/manifests/train_raw.csv")) if root.exists() else []
        roots = [p.parents[3] for p in nested if valid(p.parents[3])]
        if len(roots) == 1: return roots[0].resolve()
        raise FileNotFoundError("DATA_ROOT must contain data/processed/manifests and roi_224")
    candidates = []
    for base in [Path("/kaggle/input"), working / "steel_prepared_data"]:
        if not base.exists(): continue
        for p in sorted(base.rglob("train_raw.csv")):
            if p.parent.name == "manifests" and valid(p.parents[3]): candidates.append(p.parents[3].resolve())
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) == 1: return candidates[0]
    if len(candidates) > 1:
        raise ValueError(f"Multiple prepared datasets found. Set DATA_ROOT explicitly: {candidates}")
    for base in [Path("/kaggle/input"), working]:
        if not base.exists(): continue
        archives = sorted(base.rglob("roi224-v1.0.0.zip"))
        if archives:
            dest = working / "steel_prepared_data"; safe_extract(archives[0], dest)
            if valid(dest): return dest.resolve()
    if cfg["auto_download"]:
        p = working / "roi224-v1.0.0.zip"
        print("Downloading the prepared project ROIs; no raw-source split will be regenerated.")
        urllib.request.urlretrieve(ROI_URL, p)
        dest = working / "steel_prepared_data"; safe_extract(p, dest)
        if valid(dest): return dest.resolve()
    raise FileNotFoundError("Add roi224-v1.0.0.zip as Kaggle Input, or set DATA_ROOT. No synthetic fallback.")


def read_manifests(root, cfg):
    folder = root / "data/processed/manifests"
    names = ["train_raw", "train_aug", "train_neu_raw", "train_neu_aug", "val", "test_neu_clean", "test_enriched"]
    frames = {name: pd.read_csv(folder / f"{name}.csv") for name in names}
    required = ["filepath", "label", "class_name", "origin_id", "source", "aug_tag"]
    expected = dict(zip(names, [1938, 6600, 1224, 4500, 342, 360, 210]))
    official = Path(cfg["support_dir"]) / "official_manifests"
    checks = {}
    for name, frame in frames.items():
        if list(frame.columns) != required or frame.empty: raise ValueError(f"Invalid manifest: {name}")
        if frame[required].isna().any().any(): raise ValueError(f"Missing metadata: {name}")
        if not frame.label.isin(range(6)).all(): raise ValueError(f"Unknown labels: {name}")
        if not (frame.class_name == frame.label.map(dict(enumerate(CLASS_NAMES)))).all():
            raise ValueError(f"Label mapping changed: {name}")
        if not frame.aug_tag.isin(AUGMENTATIONS).all(): raise ValueError(f"Unknown augmentation: {name}")
        if cfg["strict_official_data"] and len(frame) != expected[name]:
            raise ValueError(f"{name}: expected {expected[name]}, found {len(frame)}")
        semantic = canonical_manifest_hash(folder / f"{name}.csv")
        if cfg["strict_official_data"]:
            if not (official / f"{name}.csv").is_file(): raise FileNotFoundError("Embedded official manifests missing")
            if semantic != canonical_manifest_hash(official / f"{name}.csv"):
                raise ValueError(f"{name}: split differs from the supplied official project split")
        checks[name] = {"rows": len(frame), "unique_origins": frame.origin_id.nunique(),
            "sha256_bytes": sha256_file(folder / f"{name}.csv"), "sha256_canonical_records": semantic}
    split_names = ["train_raw", "val", "test_neu_clean", "test_enriched"]
    seen = set()
    for name in split_names:
        ids = set(frames[name].origin_id)
        if len(ids) != len(frames[name]) or seen & ids: raise ValueError(f"Origin leakage/duplicates: {name}")
        seen |= ids
    if set(frames["train_aug"].origin_id) != set(frames["train_raw"].origin_id):
        raise ValueError("Augmented training origins differ from train_raw")
    raw = pd.concat([frames[n] for n in split_names], ignore_index=True)
    if raw.origin_id.duplicated().any(): raise ValueError("Duplicate origin in raw pool")
    # An augmented record must retain the original source and label.
    raw_lookup = raw.set_index("origin_id")
    for field in ["label", "class_name", "source"]:
        if not (frames["train_aug"][field].to_numpy() == frames["train_aug"].origin_id.map(raw_lookup[field]).to_numpy()).all():
            raise ValueError(f"Augmentation metadata mismatch: {field}")
    content_rows = []; content_splits = {}
    origin_split = {oid: name for name in split_names for oid in frames[name].origin_id}
    for row in raw.itertuples():
        p = root / row.filepath
        if not p.is_file(): raise FileNotFoundError(f"Missing source image: {p}")
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (224, 224): raise ValueError(f"Unreadable/wrong-size ROI: {p}")
        if cfg["verify_content_hashes"]:
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            split = origin_split[row.origin_id]
            content_rows.append(dict(origin_id=row.origin_id, split=split, sha256_pixels=digest, filepath=row.filepath))
            content_splits.setdefault(digest, set()).add(split)
    cross_duplicates = [k for k, v in content_splits.items() if len(v) > 1]
    if cross_duplicates:
        raise ValueError(f"Found {len(cross_duplicates)} exact pixel duplicates crossing splits. Resolve before training.")
    if cfg["strict_official_data"] and cfg["verify_content_hashes"]:
        expected_hashes = Path(cfg["support_dir"]) / "roi_pixel_hashes.csv"
        if not expected_hashes.is_file(): raise FileNotFoundError("Bundled ROI pixel hashes missing")
        known = pd.read_csv(expected_hashes).set_index("origin_id").sha256_pixels.to_dict()
        actual = {row["origin_id"]: row["sha256_pixels"] for row in content_rows}
        if known != actual: raise ValueError("ROI pixels differ from the verified v1.0.0 data asset")
    audit = {"status": "PASS", "official_split": cfg["strict_official_data"],
        "checks": checks, "zero_origin_overlap": True,
        "pixel_hash_checked": cfg["verify_content_hashes"], "cross_split_exact_duplicates": len(cross_duplicates),
        "augmentation": "Read exact aug_tag from train_aug.csv; BORDER_REFLECT_101; no online random augmentation",
        "test_enriched_note": "Held-out images from sources represented in training; not an unseen-source benchmark.",
        "roi_pixel_fingerprint": hashlib.sha256(json.dumps(content_rows,sort_keys=True).encode()).hexdigest()}
    out = Path(cfg["output_dir"])
    save_json(out / "data_audit/audit.json", audit)
    save_table(out / "data_audit/split_counts", [dict(split=k, **v) for k, v in checks.items()])
    if content_rows: pd.DataFrame(content_rows).to_csv(out / "data_audit/image_pixel_hashes.csv", index=False)
    target = out / "data_audit/manifests"; target.mkdir(parents=True, exist_ok=True)
    for p in folder.glob("*.csv"): shutil.copy2(p, target / p.name)
    if (folder / "MANIFEST_LOCK.json").exists(): shutil.copy2(folder / "MANIFEST_LOCK.json", target / "ORIGINAL_MANIFEST_LOCK.json")
    print(pd.DataFrame([dict(split=k, samples=len(v), origins=v.origin_id.nunique()) for k,v in frames.items()]).to_string(index=False))
    return frames, raw_lookup, audit


def rotate_reflect(gray, tag):
    angle, flip_h, flip_v = AUGMENTATIONS[tag]
    out = gray
    if angle:
        h,w = out.shape
        matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1)
        out = cv2.warpAffine(out, matrix, (w,h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if flip_h and flip_v: out = cv2.flip(out, -1)
    elif flip_h: out = cv2.flip(out, 1)
    elif flip_v: out = cv2.flip(out, 0)
    return np.ascontiguousarray(out, dtype=np.uint8)


def fusion(gray, mode="fusion_3ch"):
    if mode == "gray_3ch": return np.stack([gray]*3, axis=-1)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    if mode == "clahe_3ch": return np.stack([clahe]*3, axis=-1)
    if mode != "fusion_3ch": raise ValueError(mode)
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=35, sigmaSpace=35)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.clip(cv2.magnitude(gx,gy),0,255).astype(np.uint8)
    return np.stack([gray,clahe,edges], axis=-1)


def motion_blur(gray, length):
    if length <= 1: return gray.copy()
    kernel = np.zeros((length,length), np.float32); kernel[length//2,:] = 1/length
    return cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def glare(gray, rng, amplitude=0.35, sigma=45.0):
    h,w = gray.shape
    cx,cy = float(rng.uniform(.15*w,.85*w)),float(rng.uniform(.15*h,.85*h))
    yy,xx = np.mgrid[0:h,0:w].astype(np.float32)
    mask = amplitude*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*float(sigma)**2))
    return np.ascontiguousarray(np.rint(np.clip(gray.astype(np.float32)/255+mask,0,1)*255).astype(np.uint8))


def gaussian_blur(gray, sigma):
    if sigma <= 0: return gray.copy()
    return cv2.GaussianBlur(gray, (0,0), float(sigma), borderType=cv2.BORDER_REFLECT_101)


def defocus_blur(gray, radius):
    """Soft-edged disk kernel (lens defocus)."""
    r = float(radius)
    if r <= 0.5: return gray.copy()
    half = int(math.ceil(r)) + 1
    yy, xx = np.mgrid[-half:half+1, -half:half+1].astype(np.float32)
    kernel = np.clip(r + 0.5 - np.hypot(xx, yy), 0, 1).astype(np.float32)
    kernel /= kernel.sum()
    return cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def motion_blur_angle(gray, length, angle):
    """Optional random-angle motion blur. OFF by default: the held-out test blur is horizontal motion."""
    length = int(length)
    if length <= 1: return gray.copy()
    kernel = np.zeros((length,length), np.float32); kernel[length//2,:] = 1.0
    matrix = cv2.getRotationMatrix2D(((length-1)/2, (length-1)/2), float(angle), 1)
    kernel = cv2.warpAffine(kernel, matrix, (length,length), flags=cv2.INTER_LINEAR)
    kernel /= max(float(kernel.sum()), 1e-6)
    return cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def random_blur(gray, params):
    """One random blur from params['kinds']. Uses the global NumPy RNG so resume stays reproducible."""
    kinds = params["kinds"]; kind = kinds[np.random.randint(len(kinds))]
    if kind == "gaussian":
        lo, hi = params["gaussian_sigma"]; return gaussian_blur(gray, np.random.uniform(lo, hi))
    if kind == "defocus":
        lo, hi = params["defocus_radius"]; return defocus_blur(gray, np.random.uniform(lo, hi))
    if kind == "motion":
        lo, hi = params["motion_length"]
        return motion_blur_angle(gray, np.random.randint(lo, hi+1), np.random.uniform(0, 180))
    raise ValueError("Unknown blur kind: " + str(kind))


class SteelDataset(Dataset):
    blur_params = None
    gray_cache = None

    def __init__(self, frame, root, raw_lookup, cfg, cache_name, mean=None, std=None, grays=None):
        self.frame=frame.reset_index(drop=True).copy(); self.root=Path(root)
        self.raw_lookup=raw_lookup; self.cfg=cfg; self.mean=mean; self.std=std
        self.grays=grays; self.cache=None
        if cfg["cache_images"]:
            cache_dir = Path(cfg["output_dir"]).parent / "steel_tensor_cache"; cache_dir.mkdir(exist_ok=True)
            key = hashlib.sha256((self.frame.to_csv(index=False)+str(root)+cfg["input_mode"]+cv2.__version__+cache_name+cfg.get("_data_fingerprint","")).encode()).hexdigest()[:20]
            path=cache_dir/f"{key}.npy"
            expected=(len(self.frame),224,224,3)
            if path.exists():
                try:
                    arr=np.load(path,mmap_mode="r",allow_pickle=False)
                    if arr.shape==expected and arr.dtype==np.uint8: self.cache=arr
                except (OSError,ValueError): pass
            if self.cache is None:
                tmp=path.with_suffix(".tmp.npy")
                arr=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=expected)
                for i in range(len(self.frame)): arr[i]=fusion(self.gray(i),cfg["input_mode"])
                arr.flush(); del arr; tmp.replace(path)
                self.cache=np.load(path,mmap_mode="r",allow_pickle=False)

    def enable_blur_aug(self, params):
        """Train-time blur on the gray image BEFORE CLAHE/Sobel fusion, as in the stress tests."""
        if not params or not params.get("enabled"):
            self.blur_params = None; return
        if not 0 <= params["prob"] <= 1 or not params["kinds"]: raise ValueError("Invalid blur_aug")
        self.blur_params = params
        cache_dir = Path(self.cfg["output_dir"]).parent / "steel_tensor_cache"; cache_dir.mkdir(exist_ok=True)
        key = hashlib.sha256((self.frame.to_csv(index=False)+str(self.root)+"gray"+cv2.__version__+self.cfg.get("_data_fingerprint","")).encode()).hexdigest()[:20]
        path = cache_dir / f"{key}_gray.npy"; expected = (len(self.frame),224,224)
        if path.exists():
            try:
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if arr.shape == expected and arr.dtype == np.uint8: self.gray_cache = arr
            except (OSError, ValueError): pass
        if self.gray_cache is None:
            tmp = path.with_suffix(".tmp.npy")
            arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=expected)
            for i in range(len(self.frame)): arr[i] = self.gray(i)
            arr.flush(); del arr; tmp.replace(path)
            self.gray_cache = np.load(path, mmap_mode="r", allow_pickle=False)

    def gray(self,index):
        if self.grays is not None: return self.grays[index]
        row=self.frame.iloc[index]; path=self.root / row.filepath
        if path.is_file(): result=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        else:
            original=self.raw_lookup.loc[row.origin_id]
            result=cv2.imread(str(self.root/original.filepath),cv2.IMREAD_GRAYSCALE)
            if result is not None: result=rotate_reflect(result,row.aug_tag)
        if result is None or result.shape!=(224,224): raise ValueError(f"Bad image at row {index}")
        return result

    def __len__(self): return len(self.frame)

    def __getitem__(self,index):
        if self.blur_params is not None and np.random.random() < self.blur_params["prob"]:
            blurred = random_blur(np.array(self.gray_cache[index], copy=True), self.blur_params)
            a = fusion(blurred, self.cfg["input_mode"])
        else:
            a=self.cache[index] if self.cache is not None else fusion(self.gray(index),self.cfg["input_mode"])
        t=torch.from_numpy(np.array(a,copy=True)).permute(2,0,1).float().div_(255)
        if self.mean is not None:
            t=(t-torch.tensor(self.mean).view(3,1,1))/torch.tensor(self.std).view(3,1,1)
        return t.contiguous(), int(self.frame.iloc[index].label)


def channel_stats(dataset):
    sums=np.zeros(3,np.float64); sq=np.zeros(3,np.float64); count=0
    for i in range(len(dataset)):
        a=dataset.cache[i] if dataset.cache is not None else fusion(dataset.gray(i),dataset.cfg["input_mode"])
        x=a.astype(np.float64)/255
        sums+=x.sum((0,1)); sq+=(x*x).sum((0,1)); count+=x.shape[0]*x.shape[1]
    mean=sums/count; std=np.sqrt(np.maximum(sq/count-mean*mean,0))
    if (std<=1e-6).any(): raise ValueError("Degenerate train normalization")
    return dict(mean=mean.tolist(),std=std.tolist())


def make_loader(dataset,cfg,shuffle=False,seed=42):
    return DataLoader(dataset,batch_size=cfg["batch_size"],shuffle=shuffle,
        num_workers=cfg["num_workers"],pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(dataset)>cfg["batch_size"] and len(dataset)%cfg["batch_size"]==1,
        generator=torch.Generator().manual_seed(seed),persistent_workers=False)


def prepare_data(cfg):
    root=find_data_root(cfg); frames,lookup,audit=read_manifests(root,cfg)
    cfg["_data_fingerprint"]=audit["roi_pixel_fingerprint"]
    ds=SteelDataset(frames["train_aug"],root,lookup,cfg,"train")
    stats=channel_stats(ds); ds.mean=stats["mean"]; ds.std=stats["std"]
    ds.enable_blur_aug(cfg.get("blur_aug"))
    print("BlurAug:", cfg.get("blur_aug"))
    output=Path(cfg["output_dir"]); save_json(output/"normalization.json",stats)
    base={"train":ds}
    for split in ["val","test_neu_clean","test_enriched"]:
        base[split]=SteelDataset(frames[split],root,lookup,cfg,split,**stats)
    return dict(root=root,frames=frames,lookup=lookup,stats=stats,datasets=base,audit=audit)


def stress_dataset(data,cfg,kind,severity):
    original=data["datasets"]["test_neu_clean"]
    rng=np.random.default_rng(42)
    def make(i):
        g=original.gray(i)
        if kind=="blur": return motion_blur(g,int(severity))
        if kind=="gauss": return gaussian_blur(g,float(severity))
        return glare(g,rng,float(severity))
    grays=[make(i) for i in range(len(original))]
    return SteelDataset(original.frame,data["root"],data["lookup"],cfg,
        f"stress_{kind}_{severity}",grays=grays,**data["stats"])

# %% Model, reproducible training, safe epoch-boundary resume
class MSFEfficientNetSteel(nn.Module):
    """B0 feature pyramid at stride 8/16/32, spatial alignment, channel fusion."""
    def __init__(self,num_classes=6,dropout=0.2,stochastic_depth_prob=0.2):
        super().__init__()
        self.features=efficientnet_b0(weights=None,num_classes=num_classes,
            dropout=dropout,stochastic_depth_prob=stochastic_depth_prob).features
        self.indices=(3,5,8)
        def block(cin,cout):
            return nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU())
        self.lateral=nn.ModuleList([block(c,96) for c in (40,112,1280)])
        self.align=nn.AdaptiveAvgPool2d((7,7))
        self.conv_head=block(288,256)
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.classifier=nn.Sequential(nn.Dropout(dropout),nn.Linear(256,num_classes))

    def extract_features(self,x):
        maps=[]
        for i,layer in enumerate(self.features):
            x=layer(x)
            if i in self.indices:
                maps.append(self.align(self.lateral[len(maps)](x)))
        fused=self.conv_head(torch.cat(maps,dim=1))
        return self.pool(fused).flatten(1)

    def forward_with_features(self,x):
        features=self.extract_features(x)
        return self.classifier(features),features

    def forward(self,x):
        return self.forward_with_features(x)[0]


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)


def set_epoch_lr(optimizer,epoch,cfg):
    """Explicit schedule: no private optimizer._step_count dependency.

    Matches the project lambda's intended 0-based per-epoch LR, including its
    last-epoch convention (eta_min is approached, not reached in epoch 80).
    """
    warm=cfg["warmup_epochs"]; total=cfg["epochs"]; start=cfg["learning_rate"]
    if warm>0 and epoch<warm: lr=start*(epoch+1)/warm
    else:
        progress=min(max((epoch-warm)/max(1,total-warm),0),1)
        lr=cfg["eta_min"]+(start-cfg["eta_min"])*.5*(1+math.cos(math.pi*progress))
    for group in optimizer.param_groups: group["lr"]=lr
    return lr


def atomic_torch_save(obj,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp"); torch.save(obj,tmp); tmp.replace(path)


def load_weights(path,device="cpu",trusted_resume=False):
    # Resume contains Python/NumPy RNG states. Only use this for your own files.
    return torch.load(path,map_location=device,weights_only=not trusted_resume)


def model_kwargs(cfg):
    return dict(num_classes=6,dropout=cfg["dropout"],stochastic_depth_prob=cfg["stochastic_depth_prob"])


def run_validation(model,loader,device,cfg):
    model.eval(); total_loss=0; labels=[]; preds=[]; n=0
    criterion=nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    with torch.inference_mode():
        for images,targets in loader:
            images=images.to(device); targets=targets.to(device)
            with torch.amp.autocast("cuda",enabled=device.type=="cuda" and cfg["amp"]):
                logits=model(images); loss=criterion(logits,targets)
            total_loss+=loss.item()*len(targets); n+=len(targets)
            labels.extend(targets.cpu().tolist()); preds.extend(logits.argmax(1).cpu().tolist())
    _,_,f1,_=precision_recall_fscore_support(labels,preds,labels=list(range(6)),average=None,zero_division=0)
    return dict(val_loss=total_loss/n,val_acc=float(accuracy_score(labels,preds)),val_f1=float(f1.mean()))


def resume_candidates(seed,cfg):
    stem=f"msf_efficientnet_b0_blurAug_seed{seed}"
    paths=[Path(cfg["output_dir"])/"checkpoints"/(stem+"_last.pth")]
    if cfg["resume_dir"] and not paths[0].is_file():
        base=Path(cfg["resume_dir"])
        paths+=sorted(base.rglob(stem+"_last.pth"))
    if len(paths)>2: raise ValueError("Multiple last checkpoints. Narrow RESUME_FROM.")
    return [p for p in paths if p.is_file()]


def train_one_seed(seed,data,cfg,deadline=None):
    seed_everything(seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=MSFEfficientNetSteel(**model_kwargs(cfg)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda" and cfg["amp"],init_scale=1024)
    loader=make_loader(data["datasets"]["train"],cfg,True,seed)
    val_loader=make_loader(data["datasets"]["val"],cfg)
    criterion=nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    out=Path(cfg["output_dir"]); ckdir=out/"checkpoints"; ckdir.mkdir(exist_ok=True)
    stem=f"msf_efficientnet_b0_blurAug_seed{seed}"; best_path=ckdir/(stem+"_best.pth"); last_path=ckdir/(stem+"_last.pth")
    history=[]; start_epoch=0; best_f1=-1.; best_loss=math.inf; best_epoch=0; start=time.perf_counter()
    candidates=resume_candidates(seed,cfg) if cfg["resume"] else []
    if candidates:
        payload=load_weights(candidates[0],device,trusted_resume=True)
        for key in ["epochs","batch_size","learning_rate","weight_decay","warmup_epochs","eta_min",
                    "label_smoothing","input_mode","dropout","stochastic_depth_prob","amp","grad_clip_norm","model_key","msf","blur_aug"]:
            if payload["config"][key]!=cfg[key]: raise ValueError(f"Resume recipe changed: {key}")
        if payload["split_fingerprint"]!=data["audit"]["checks"]["train_aug"]["sha256_canonical_records"]:
            raise ValueError("Resume training split changed")
        if payload["normalization"]!=data["stats"]: raise ValueError("Resume normalization changed")
        model.load_state_dict(payload["model_state_dict"]); optimizer.load_state_dict(payload["optimizer_state_dict"])
        scaler.load_state_dict(payload["scaler_state_dict"])
        start_epoch=payload["completed_epochs"]; history=payload["history"]
        best_f1=payload["best_f1"]; best_loss=payload["best_loss"]; best_epoch=payload["best_epoch"]
        random.setstate(payload["rng_python"]); np.random.set_state(payload["rng_numpy"])
        torch.set_rng_state(payload["rng_torch"].cpu())
        if device.type=="cuda" and payload["rng_cuda"]:
            torch.cuda.set_rng_state_all([x.cpu() for x in payload["rng_cuda"]])
        loader.generator.set_state(payload["loader_rng"].cpu())
        prior_best=candidates[0].with_name(stem+"_best.pth")
        if prior_best.resolve()!=best_path.resolve() or not best_path.is_file():
            if not prior_best.is_file(): raise FileNotFoundError("Resume requires BOTH best and last checkpoints")
            shutil.copy2(prior_best,best_path)
        if candidates[0].resolve()!=last_path.resolve(): shutil.copy2(candidates[0],last_path)
        save_table(out/"histories"/stem,history,"Resumed history; loss/F1/accuracy use fractions.")
        print(f"Resume seed {seed}: epoch {start_epoch}/{cfg['epochs']}")
    interrupted=False
    try:
        for epoch in range(start_epoch,cfg["epochs"]):
            if deadline and time.monotonic()>=deadline:
                interrupted=True; print("Session budget reached at an epoch boundary."); break
            epoch_start=time.perf_counter(); lr=set_epoch_lr(optimizer,epoch,cfg)
            model.train(); total=0; loss_sum=0; correct=0; updates=0
            for images,targets in loader:
                images=images.to(device,non_blocking=device.type=="cuda"); targets=targets.to(device,non_blocking=device.type=="cuda")
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda",enabled=device.type=="cuda" and cfg["amp"]):
                    logits=model(images); loss=criterion(logits,targets)
                if not torch.isfinite(loss): raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(),cfg["grad_clip_norm"])
                previous_scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
                updates+=int(scaler.get_scale()>=previous_scale)
                loss_sum+=loss.item()*len(targets); correct+=(logits.argmax(1)==targets).sum().item(); total+=len(targets)
            if not updates: raise FloatingPointError("No successful optimizer updates this epoch")
            metrics=run_validation(model,val_loader,device,cfg)
            row=dict(epoch=epoch+1,train_loss=loss_sum/total,train_acc=correct/total,lr=lr,
                optimizer_updates=updates,epoch_seconds=time.perf_counter()-epoch_start,**metrics)
            history.append(row)
            improved=metrics["val_f1"]>best_f1+1e-5 or (abs(metrics["val_f1"]-best_f1)<=1e-5 and metrics["val_loss"]<best_loss)
            if improved:
                best_f1=metrics["val_f1"]; best_loss=metrics["val_loss"]; best_epoch=epoch+1
                atomic_torch_save(dict(format_version=1,model_name="msf_efficientnet_b0_blurAug",model_kwargs=model_kwargs(cfg),
                    model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    input_mode=cfg["input_mode"],norm_mean=data["stats"]["mean"],norm_std=data["stats"]["std"],
                    class_names=CLASS_NAMES,seed=seed,best_epoch=best_epoch,val_macro_f1=best_f1,
                    config=cfg,split_fingerprint=data["audit"]["checks"]["train_aug"]["sha256_canonical_records"]),best_path)
            atomic_torch_save(dict(format_version=1,seed=seed,config=cfg,normalization=data["stats"],
                split_fingerprint=data["audit"]["checks"]["train_aug"]["sha256_canonical_records"],
                model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                scaler_state_dict=scaler.state_dict(),completed_epochs=epoch+1,history=history,
                best_f1=best_f1,best_loss=best_loss,best_epoch=best_epoch,
                rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
                loader_rng=loader.generator.get_state()),last_path)
            save_table(out/"histories"/stem,history,"Loss/F1/accuracy use [0,1]; evaluation tables use percent.")
            save_json(out/"run_status.json",dict(state="training",seed=seed,completed_epochs=epoch+1,best_epoch=best_epoch))
            print(f"seed={seed} epoch={epoch+1:02d}/{cfg['epochs']} lr={lr:.6g} train_loss={row['train_loss']:.4f} val_F1={100*row['val_f1']:.2f}% best={best_epoch} time={row['epoch_seconds']:.1f}s",flush=True)
    except KeyboardInterrupt:
        interrupted=True
        print("Interrupted. Resume uses the last fully saved epoch; an unfinished epoch will be repeated.")
    finally:
        del model,optimizer,scaler,loader,val_loader; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    save_json(out/"histories"/(stem+"_summary.json"),dict(seed=seed,best_epoch=best_epoch,
        best_val_macro_f1=best_f1,completed_epochs=len(history),invocation_seconds=time.perf_counter()-start,interrupted=interrupted))
    return len(history)==cfg["epochs"] and not interrupted

# %% Evaluation, per-image predictions, complexity, same-device timing
def metric_bundle(y,logits):
    y=np.asarray(y,dtype=np.int64); logits=np.asarray(logits,dtype=np.float32)
    probs=torch.softmax(torch.from_numpy(logits),dim=1).numpy(); pred=probs.argmax(1)
    p,r,f,s=precision_recall_fscore_support(y,pred,labels=list(range(6)),average=None,zero_division=0)
    return dict(num_samples=len(y),accuracy=float(accuracy_score(y,pred)*100),
        macro_precision=float(p.mean()*100),macro_recall=float(r.mean()*100),macro_f1=float(f.mean()*100),
        per_class_precision=dict(zip(CLASS_NAMES,(p*100).tolist())),
        per_class_recall=dict(zip(CLASS_NAMES,(r*100).tolist())),
        per_class_f1=dict(zip(CLASS_NAMES,(f*100).tolist())),
        per_class_support=dict(zip(CLASS_NAMES,s.tolist())),
        confusion_matrix=confusion_matrix(y,pred,labels=list(range(6))).tolist()),probs,pred


def predict_dataset(model,dataset,cfg,device):
    model.eval(); ys=[]; logits=[]; features=[]
    with torch.inference_mode():
        for x,y in make_loader(dataset,cfg):
            # Final evaluation is FP32, matching the project's evaluation protocol.
            z,f=model.forward_with_features(x.to(device))
            logits.append(z.cpu().float().numpy()); features.append(f.cpu().float().numpy()); ys.append(y.numpy())
    return dict(labels=np.concatenate(ys),logits=np.concatenate(logits),embeddings=np.concatenate(features))


def summarize_prediction(raw,frame,seed,split,cfg,save_predictions=True):
    metrics,probs,pred=metric_bundle(raw["labels"],raw["logits"])
    if save_predictions:
        rows=frame.reset_index(drop=True).copy()
        rows.insert(0,"split",split); rows.insert(0,"seed",seed)
        rows["true_label"]=raw["labels"]; rows["pred_label"]=pred
        rows["pred_class"]=[CLASS_NAMES[i] for i in pred]
        rows["confidence"]=probs.max(1); rows["correct"]=raw["labels"]==pred
        for j,name in enumerate(CLASS_NAMES): rows["prob_"+name]=probs[:,j]
        folder=Path(cfg["output_dir"])/"predictions"; folder.mkdir(exist_ok=True)
        rows.to_csv(folder/f"seed{seed}_{split}.csv",index=False)
    return metrics


def benchmark_model(model,cfg):
    params=sum(p.numel() for p in model.parameters()); macs_g=None; profile_error=None
    try:
        from thop import profile
        prof=copy.deepcopy(model).cpu().eval()
        with torch.no_grad(): macs,_=profile(prof,inputs=(torch.zeros(1,3,224,224),),verbose=False)
        macs_g=float(macs)/1e9; del prof
    except Exception as exc:
        profile_error=str(exc)
        print("WARNING: GMACs unavailable; see hardware.profile_error:",profile_error)
    def timing(device,warmup,runs):
        m=copy.deepcopy(model).to(device).eval(); x=torch.zeros(1,3,224,224,device=device)
        with torch.inference_mode():
            for _ in range(warmup): m(x)
            if device=="cuda": torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(runs): m(x)
            if device=="cuda": torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000/runs
        del m,x
        return ms
    gpu=timing("cuda",cfg["latency_gpu_warmup"],cfg["latency_gpu_runs"]) if torch.cuda.is_available() else None
    cpu=timing("cpu",cfg["latency_cpu_warmup"],cfg["latency_cpu_runs"])
    return dict(params=params,params_m=params/1e6,macs_g=macs_g,profile_error=profile_error,
        gpu_latency_ms=gpu,gpu_fps=1000/gpu if gpu else None,cpu_latency_ms=cpu,cpu_fps=1000/cpu,
        timing_protocol="FP32 batch=1 forward only; excludes image IO/preprocessing/host-to-device transfer",
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu_threads=torch.get_num_threads(),profiler="thop; GMACs, not doubled FLOPs")


def evaluate_one_seed(seed,data,cfg):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint=Path(cfg["output_dir"])/"checkpoints"/f"msf_efficientnet_b0_blurAug_seed{seed}_best.pth"
    if not checkpoint.is_file() and cfg["resume_dir"]:
        candidates=sorted(Path(cfg["resume_dir"]).rglob(checkpoint.name))
        if len(candidates)!=1: raise FileNotFoundError(f"Expected one {checkpoint.name}, got {candidates}")
        checkpoint.parent.mkdir(exist_ok=True); shutil.copy2(candidates[0],checkpoint)
    ck=load_weights(checkpoint)
    if ck["class_names"]!=CLASS_NAMES or ck["input_mode"]!=cfg["input_mode"]: raise ValueError("Checkpoint input/labels changed")
    if ck["norm_mean"]!=data["stats"]["mean"] or ck["norm_std"]!=data["stats"]["std"]:
        raise ValueError("Checkpoint normalization differs from this dataset")
    if ck["split_fingerprint"]!=data["audit"]["checks"]["train_aug"]["sha256_canonical_records"]:
        raise ValueError("Evaluation checkpoint split differs")
    if ck["seed"]!=seed or any(ck["config"][k]!=cfg[k] for k in RECIPE+["msf","model_key","blur_aug"]): raise ValueError("Evaluation checkpoint seed or recipe mismatch")
    if ck["config"]["epochs"]!=cfg["epochs"]: raise ValueError("Evaluation planned epoch count differs from checkpoint recipe")
    history_path=Path(cfg["output_dir"])/f"histories/msf_efficientnet_b0_blurAug_seed{seed}.csv"
    if not history_path.exists() and cfg["resume_dir"]:
        old_histories=sorted(Path(cfg["resume_dir"]).rglob(history_path.name))
        if len(old_histories)==1:
            history_path.parent.mkdir(exist_ok=True);shutil.copy2(old_histories[0],history_path)
    recorded_epochs=0
    if history_path.exists():
        history=pd.read_csv(history_path)
        if history.epoch.tolist()!=list(range(1,len(history)+1)): raise ValueError("History epoch sequence is invalid")
        recorded_epochs=len(history)
    model=MSFEfficientNetSteel(**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model_state_dict"],strict=True); model.eval()
    summary=dict(seed=seed,best_epoch=ck["best_epoch"],val_macro_f1_ckpt=ck["val_macro_f1"],
        planned_epochs=cfg["epochs"],recorded_epochs=recorded_epochs,
        training_history_complete=recorded_epochs==cfg["epochs"],
        checkpoint=str(checkpoint),checkpoint_size_mb=checkpoint.stat().st_size/1024**2,
        hardware=benchmark_model(model,cfg),splits={})
    raw_results={}
    for split in ["val","test_neu_clean","test_enriched"]:
        raw=predict_dataset(model,data["datasets"][split],cfg,device)
        summary["splits"][split]=summarize_prediction(raw,data["datasets"][split].frame,seed,split,cfg)
        raw_results[split]=raw
    fixed={}
    for kind,severity,name in [("blur",7,"test_blur_7px"),("blur",11,"test_blur_11px"),("glare",.35,"test_glare")]:
        ds=stress_dataset(data,cfg,kind,severity)
        raw=predict_dataset(model,ds,cfg,device)
        summary["splits"][name]=summarize_prediction(raw,ds.frame,seed,name,cfg)
        fixed[(kind,severity)]=raw; del ds
    raw={k:np.concatenate([fixed[("blur",7)][k],fixed[("blur",11)][k]]) for k in ["labels","logits","embeddings"]}
    frames=pd.concat([data["datasets"]["test_neu_clean"].frame]*2,ignore_index=True)
    frames["stress_variant"]=["blur_7px"]*(len(frames)//2)+["blur_11px"]*(len(frames)//2)
    summary["splits"]["test_blur"]=summarize_prediction(raw,frames,seed,"test_blur",cfg)
    raw_results["test_blur"]=raw
    progressive=[]
    if cfg["progressive_stress"]:
        for kind,values in [("blur",[0,3,5,7,9,11,15]),("glare",[0,.20,.35,.50]),("gauss",[0,1,2,3,4])]:
            for value in values:
                if value==0: result=summary["splits"]["test_neu_clean"]
                elif (kind,value) in fixed: result=metric_bundle(fixed[(kind,value)]["labels"],fixed[(kind,value)]["logits"])[0]
                else:
                    ds=stress_dataset(data,cfg,kind,value); rr=predict_dataset(model,ds,cfg,device)
                    result=metric_bundle(rr["labels"],rr["logits"])[0]; del ds,rr
                progressive.append(dict(seed=seed,kind=kind,severity=value,macro_f1=result["macro_f1"],accuracy=result["accuracy"]))
    folder=Path(cfg["output_dir"])/"evaluation"; folder.mkdir(exist_ok=True)
    save_json(folder/f"seed{seed}_metrics.json",summary)
    save_table(folder/f"seed{seed}_progressive",progressive,"Same clean test origins; RNG seed 42 reset per glare severity.")
    np.savez_compressed(folder/f"seed{seed}_clean_arrays.npz",**raw_results["test_neu_clean"])
    if cfg["explainability"]:
        explain_model(model,data,cfg,seed)
        plot_embedding(raw_results["test_neu_clean"],cfg,seed)
    del model,ck; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    print(f"Evaluation seed={seed}: Clean F1={summary['splits']['test_neu_clean']['macro_f1']:.2f} Enriched F1={summary['splits']['test_enriched']['macro_f1']:.2f}")
    return summary,raw_results,progressive

# %% Figures and explainability
def plot_data(data,cfg):
    folder=Path(cfg["output_dir"])/"figures"
    fig,ax=plt.subplots(figsize=(16,3))
    boxes=["224 x 224\nGray/CLAHE/Sobel","B0 stages 3/5/8\n28, 14, 7 px","1x1 projections\n96 per scale","Pool to 7 x 7\nConcat: 288","1x1 to 256\nGlobal pool","Dropout 0.2\nLinear to 6"]
    for i,label in enumerate(boxes):
        ax.text(i,0,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.6",fc="#e8f0fe",ec="#345"))
        if i<len(boxes)-1: ax.annotate("",xy=(i+.72,0),xytext=(i+.28,0),arrowprops=dict(arrowstyle="->"))
    ax.set(xlim=(-.7,5.7),ylim=(-.8,.8),title="MSF-EfficientNet-B0 (+BlurAug) | Feature fusion at three spatial scales"); ax.axis("off")
    save_figure(fig,folder/"fig01_architecture",cfg)
    samples=[]
    ds=data["datasets"]["test_neu_clean"]
    for label in range(6):
        index=int(np.flatnonzero(ds.frame.label.to_numpy()==label)[0]); samples.append(ds.gray(index))
    fig,axes=plt.subplots(6,4,figsize=(10,13))
    for i,g in enumerate(samples):
        a=fusion(g,cfg["input_mode"])
        for j,img in enumerate([g,a[:,:,0],a[:,:,1],a[:,:,2]]):
            axes[i,j].imshow(img,cmap="gray",vmin=0,vmax=255); axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            if i==0: axes[i,j].set_title(["Original","C0 Gray","C1 CLAHE","C2 Sobel"][j])
            if j==0: axes[i,j].set_ylabel(CLASS_NAMES[i])
    fig.tight_layout(); save_figure(fig,folder/"fig02_preprocessing",cfg)
    rows=[]
    for split in ["train_raw","train_aug","val","test_neu_clean","test_enriched"]:
        for name,group in data["frames"][split].groupby("class_name"):
            rows.append(dict(split=split,class_name=name,count=len(group)))
    save_table(Path(cfg["output_dir"])/"tables/data_distribution",rows)
    fig,ax=plt.subplots(figsize=(11,4))
    pd.DataFrame(rows).pivot(index="class_name",columns="split",values="count").reindex(CLASS_NAMES).plot.bar(ax=ax)
    ax.set(title="Locked project splits; augmented training rows are not independent originals",ylabel="Samples",xlabel="")
    ax.tick_params(axis="x",rotation=20); fig.tight_layout(); save_figure(fig,folder/"fig03_data_distribution",cfg)


def explain_model(model,data,cfg,seed):
    device=next(model.parameters()).device; ds=data["datasets"]["test_neu_clean"]
    fig,axes=plt.subplots(6,3,figsize=(9,14)); rows=[]
    # Disabling in-place activations preserves values while making gradient hooks safe.
    for layer in model.modules():
        if hasattr(layer,"inplace"): layer.inplace=False
    for label in range(6):
        index=int(np.flatnonzero(ds.frame.label.to_numpy()==label)[0]); gray=ds.gray(index)
        x,_=ds[index]; captures={}
        def hook(module,inputs,output):
            captures["activation"]=output
            output.register_hook(lambda grad: captures.update(gradient=grad))
        handle=model.conv_head.register_forward_hook(hook)
        try:
            model.eval(); model.zero_grad(set_to_none=True)
            logits=model(x.unsqueeze(0).to(device)); predicted=int(logits.argmax(1))
            logits[0,predicted].backward()
            weights=captures["gradient"].mean((2,3),keepdim=True)
            cam=(weights*captures["activation"]).sum(1).relu().detach()[0].cpu().numpy()
            cam=cv2.resize(cam,(224,224)); cam=(cam-cam.min())/(np.ptp(cam)+1e-8)
        finally: handle.remove()
        heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(cam*255),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
        overlay=np.clip(.55*np.repeat(gray[:,:,None],3,axis=2)+.45*heat,0,255).astype(np.uint8)
        for j,img in enumerate([gray,cam,overlay]):
            axes[label,j].imshow(img,cmap="gray" if j==0 else "jet" if j==1 else None); axes[label,j].axis("off")
        axes[label,0].set_title("True: "+CLASS_NAMES[label],fontsize=9)
        axes[label,2].set_title("Pred: "+CLASS_NAMES[predicted],fontsize=9)
        rows.append(dict(seed=seed,origin_id=str(ds.frame.iloc[index].origin_id),true_class=CLASS_NAMES[label],pred_class=CLASS_NAMES[predicted]))
    fig.suptitle("Grad-CAM for predicted class; first locked clean-test sample per class")
    fig.tight_layout(); save_figure(fig,Path(cfg["output_dir"])/f"figures/fig10_gradcam_seed{seed}",cfg)
    save_table(Path(cfg["output_dir"])/f"evaluation/seed{seed}_gradcam_samples",rows)


def plot_embedding(raw,cfg,seed):
    features=raw["embeddings"]; labels=raw["labels"]
    n=len(labels); perplexity=min(30,max(2,(n-1)//3))
    if n<4: return
    projected=TSNE(n_components=2,perplexity=perplexity,init="pca",learning_rate="auto",random_state=42).fit_transform(features)
    metrics={"silhouette_256d":float(silhouette_score(features,labels)),
        "davies_bouldin_256d":float(davies_bouldin_score(features,labels)),
        "note":"Quality metrics computed in original feature space; t-SNE is qualitative."}
    save_json(Path(cfg["output_dir"])/f"evaluation/seed{seed}_embedding_quality.json",metrics)
    fig,ax=plt.subplots(figsize=(8,6))
    for label,name in enumerate(CLASS_NAMES):
        mask=labels==label; ax.scatter(projected[mask,0],projected[mask,1],s=12,label=name,alpha=.8)
    ax.legend(fontsize=8); ax.set_title(f"MSF-EfficientNet-B0 clean test t-SNE, seed {seed}")
    save_figure(fig,Path(cfg["output_dir"])/f"figures/fig11_tsne_seed{seed}",cfg)


def plot_evaluation(summary,raw,cfg):
    seed=summary["seed"]; folder=Path(cfg["output_dir"])/"figures"
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ax,split in zip(axes,["test_neu_clean","test_enriched","test_blur"]):
        cm=np.array(summary["splits"][split]["confusion_matrix"])
        norm=cm/np.maximum(cm.sum(1,keepdims=True),1)
        ax.imshow(norm,vmin=0,vmax=1,cmap="Blues")
        for i in range(6):
            for j in range(6): ax.text(j,i,f"{100*norm[i,j]:.0f}",ha="center",va="center",fontsize=8,color="white" if norm[i,j]>.5 else "black")
        ax.set(xticks=range(6),yticks=range(6),xticklabels=CLASS_NAMES,yticklabels=CLASS_NAMES,
            xlabel="Predicted",ylabel="True",title=f"{split} (%)")
        ax.tick_params(axis="x",rotation=65)
    fig.tight_layout(); save_figure(fig,folder/f"fig06_confusion_seed{seed}",cfg)
    y=raw["test_neu_clean"]["labels"]; _,probs,_=metric_bundle(y,raw["test_neu_clean"]["logits"])
    fig,axes=plt.subplots(1,2,figsize=(12,5)); curve_rows=[]
    for label,name in enumerate(CLASS_NAMES):
        binary=(y==label).astype(int)
        fpr,tpr,_=roc_curve(binary,probs[:,label]); precision,recall,_=precision_recall_curve(binary,probs[:,label])
        axes[0].plot(fpr,tpr,label=f"{name}: {auc(fpr,tpr):.5f}")
        axes[1].plot(recall,precision,label=f"{name}: {average_precision_score(binary,probs[:,label]):.5f}")
        curve_rows.append(dict(seed=seed,class_name=name,roc_auc=auc(fpr,tpr),average_precision=average_precision_score(binary,probs[:,label])))
    axes[0].plot([0,1],[0,1],"k--",alpha=.3)
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="One-vs-rest ROC (clean test)")
    axes[1].set(xlabel="Recall",ylabel="Precision",title="One-vs-rest PR (clean test)")
    for ax in axes: ax.legend(fontsize=7);ax.grid(alpha=.2)
    axes[0].set(xlim=(-.03,1.03),ylim=(-.03,1.03)); axes[1].set(xlim=(-.03,1.03),ylim=(-.03,1.03))
    fig.tight_layout(); save_figure(fig,folder/f"fig07_roc_pr_seed{seed}",cfg)
    save_table(Path(cfg["output_dir"])/f"tables/seed{seed}_roc_pr",curve_rows)


def mean_std(values):
    values=np.array(values,dtype=float)
    return float(values.mean()),float(values.std(ddof=1)) if len(values)>1 else None


RECIPE=["epochs","batch_size","learning_rate","weight_decay","warmup_epochs","eta_min","label_smoothing",
        "dropout","stochastic_depth_prob","input_mode","pretrained","amp","grad_clip_norm"]
def compare_b0(results,flat,perclass,progressive,comparison,own,cfg):
    out=Path(cfg["output_dir"]); base=out/"baseline_b0"; tab=out/"tables"
    ref=json.loads((base/"config.json").read_text())
    seeds=[r["seed"] for r in results]
    histories=[]; checkpoints=[]
    for r in results:
        seed=r["seed"]; p=out/f"histories/msf_efficientnet_b0_blurAug_seed{seed}.csv"
        if not p.exists(): continue
        h=pd.read_csv(p); h.insert(0,"seed",seed); h.insert(0,"model",own["model"])
        histories.append(h)
        first=h.loc[h.val_f1>=.95,"epoch"]
        checkpoints.append(dict(seed=seed,recorded_epochs=len(h),best_epoch=r["best_epoch"],
            first_val_f1_95=int(first.iloc[0]) if len(first) else None,best_val_f1_pct=100*r["val_macro_f1_ckpt"],
            final_train_loss=float(h.train_loss.iloc[-1]),train_seconds=float(h.epoch_seconds.sum())))
    if histories:
        history=pd.concat(histories,ignore_index=True)
        save_table(tab/"history_all_seeds",history.to_dict("records"),"Accuracy and F1 are fractions. One row per epoch per seed.")
        save_table(tab/"checkpoint_summary",checkpoints)
    save_table(tab/"hardware_per_seed",[dict(model=own["model"],seed=r["seed"],**r["hardware"]) for r in results])
    save_table(tab/"model_summary",[dict(**own,seeds=",".join(map(str,seeds)),input_mode=cfg["input_mode"],data_sha256=cfg["_data_fingerprint"])])
    mismatch=[k for k in RECIPE+["_data_fingerprint"] if cfg.get(k)!=ref.get(k)]
    if not cfg["strict_official_data"] or cfg["allow_test_data"]: mismatch.append("development_data")
    if not own["training_history_complete"]: mismatch.append("incomplete_history")
    if not set(seeds)<=set(ref["seeds"]): mismatch.append("seed")
    save_json(out/"comparison_status.json",dict(mismatches=mismatch,evaluated_seeds=seeds,
        full_comparison=not mismatch and sorted(seeds)==sorted(ref["seeds"]),baseline="Archived EfficientNet-B0 Kaggle results"))
    if mismatch:
        print("Bỏ qua so sánh trực tiếp với B0 do khác cấu hình:",mismatch)
        return
    old=pd.read_csv(base/"tables/comparison_with_project.csv").query("model_key=='efficientnet_b0'").iloc[0].to_dict()
    old["metrics_origin"]="archived_Kaggle_B0_3_seeds"
    comparison.append(old)
    def paired(name,new,keys):
        a=pd.read_csv(base/"tables"/(name+".csv"))
        a=a[a.seed.isin(seeds)]
        b=pd.DataFrame(new)
        pair=a.merge(b,on=keys,suffixes=("_b0","_msf"),how="outer",indicator=True,validate="one_to_one")
        if not pair._merge.eq("both").all(): raise ValueError("Unmatched rows: "+name)
        return pair.drop(columns="_merge")
    pairs=paired("per_seed_metrics",flat,["seed","split","num_samples"])
    metrics=["accuracy","macro_f1","macro_precision","macro_recall"]
    for k in metrics: pairs[k+"_delta_pp"]=pairs[k+"_msf"]-pairs[k+"_b0"]
    save_table(tab/"paired_by_seed",pairs.to_dict("records"),"MSF minus original B0 in percentage points.")
    rows=[]
    for split in dict.fromkeys(x["split"] for x in flat):
        g=pairs[pairs.split==split]
        row=dict(split=split,n_seeds=len(g))
        for k in metrics:
            for suffix in ["b0","msf","delta_pp"]:
                col=k+"_"+suffix
                row[col+"_mean"],row[col+"_std"]=mean_std(g[col])
        rows.append(row)
    save_table(tab/"vs_b0",rows,"Matching seeds only. Sample SD. Delta = MSF minus B0, percentage points.")
    pc=paired("per_class_metrics",perclass,["seed","split","class_name","support"])
    pc["f1_delta_pp"]=pc.f1_msf-pc.f1_b0
    save_table(tab/"per_class_vs_b0",pc.to_dict("records"))
    if progressive:
        prog=paired("progressive_stress",[p for p in progressive if p["kind"] in ("blur","glare")],["seed","kind","severity"])
        prog["macro_f1_delta_pp"]=prog.macro_f1_msf-prog.macro_f1_b0
        save_table(tab/"stress_vs_b0",prog.to_dict("records"))
    fig,ax=plt.subplots(figsize=(10,5))
    x=np.arange(len(rows))
    for off,key,label,color in [(-.16,"b0","EfficientNet-B0","#425779"),(.16,"msf","MSF-EfficientNet-B0 (+BlurAug)","#008474")]:
        y=[r["macro_f1_"+key+"_mean"] for r in rows]
        err=[r["macro_f1_"+key+"_std"] for r in rows] if len(seeds)>1 else None
        ax.barh(x+off,y,height=.29,xerr=err,capsize=3,label=label,color=color)
    ax.set(yticks=x,yticklabels=[r["split"] for r in rows],xlabel="Macro-F1 (%)",xlim=(0,115),
           title=f"Matched seeds {seeds} | mean and sample SD" if len(seeds)>1 else f"Matched seed {seeds}")
    ax.invert_yaxis(); ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2)
    fig.tight_layout(); save_figure(fig,out/"figures/fig13_vs_b0",cfg)
    original=pd.concat([pd.read_csv(base/f"histories/efficientnet_b0_seed{s}.csv").assign(seed=s,model="EfficientNet-B0") for s in seeds])
    combined=pd.concat([original,history],ignore_index=True)
    combined.to_csv(tab/"history_b0_and_msf.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,key in zip(axes.flat,["train_loss","val_loss","val_acc","val_f1"]):
        for (model,g),color in zip(combined.groupby("model"),["#425779","#008474"]):
            group=g.groupby("epoch")[key]; m=group.mean()
            ax.plot(m.index,m.values,color=color,label=model)
            if len(seeds)>1:
                sd=group.std()
                ax.fill_between(m.index,(m-sd).values,(m+sd).values,alpha=.14,color=color)
        ax.set(title=key,xlabel="Epoch");ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=8);fig.tight_layout();save_figure(fig,out/"figures/fig14_history_vs_b0",cfg)

def render_report(out,results,cfg):
    import base64,html
    status=json.loads((out/"comparison_status.json").read_text())
    label="Đủ 3 seed cùng cấu hình B0" if status["full_comparison"] else "Kết quả tạm thời hoặc khác cấu hình chuẩn"
    parts=['<!doctype html><html lang="vi"><meta charset="utf-8"><title>MSF-EfficientNet-B0 (+BlurAug)</title><style>body{max-width:1120px;margin:auto;padding:3%;font:16px/1.5 system-ui;color:#153452}h2{border-top:3px solid #148578;padding-top:15px}div{overflow:auto}table{border-collapse:collapse;font-size:14px}th,td{padding:7px;border:1px solid #dae5ee}th{background:#eff8fc}img{max-width:100%}</style><h1>MSF-EfficientNet-B0 (+BlurAug)</h1>',label,html.escape(str(status["evaluated_seeds"]))]
    def table(name,cols=None):
        p=out/"tables"/(name+".csv")
        if p.exists():
            a=pd.read_csv(p)
            parts.append("<div>"+(a[cols] if cols else a).to_html(index=False,float_format=lambda v:f"{v:.3f}",na_rep="—")+"</div>")
    def image(name):
        p=out/"figures"/(name+".png")
        if p.exists(): parts.append(f'<h3>{name}</h3><img alt="{name}" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">')
    parts.append("<h2>1. Cấu hình và kiến trúc</h2><pre>"+html.escape(json.dumps({k:cfg[k] for k in RECIPE+["seeds","msf"]},indent=2))+"</pre>")
    image("fig01_architecture");table("hardware_per_seed")
    parts.append("<h2>2. Quá trình học và checkpoint theo validation</h2>")
    table("checkpoint_summary");image("fig04_learning_curves")
    parts.append("<h2>3. Ma trận nhầm lẫn theo hàng (%) · Clean, Enriched, Blur</h2>")
    for r in results: image("fig06_confusion_seed"+str(r["seed"]))
    parts.append("<h2>4. Đánh giá (%) và độ lệch chuẩn mẫu</h2>")
    for name in ["metrics_mean_std","per_class_mean_std","comparison_with_project"]: table(name)
    parts.append("<h2>5. Độ bền vững và trực quan hóa</h2>")
    image("fig08_per_class_f1");image("fig09_progressive_stress")
    for r in results:
        for name in ["fig10_gradcam","fig11_tsne","fig07_roc_pr"]:image(name+"_seed"+str(r["seed"]))
    parts.append("<h2>6. Đối chiếu với EfficientNet-B0</h2>")
    if not status["mismatches"]:
        parts.append("Cùng seed. Chênh lệch tính bằng điểm phần trăm, lấy MSF trừ B0. B0 lấy từ lần chạy Kaggle trước.")
        table("vs_b0",["split","n_seeds","macro_f1_b0_mean","macro_f1_msf_mean","macro_f1_delta_pp_mean","macro_f1_delta_pp_std"])
        image("fig13_vs_b0");image("fig14_history_vs_b0")
    else: parts.append(html.escape(str(status["mismatches"])))
    parts.append("<h2>7. So với các báo cáo trước (không ghép cặp)</h2><p>Giá trị B0, MSF, Gated-MSF được chép từ báo cáo cũ, không tính lại. Test blur là nhòe chuyển động ngang 7/11 px; BlurAug chỉ huấn luyện với Gaussian/defocus nên đây là họ nhòe chưa thấy. Đường Gaussian là họ nhòe đã thấy khi huấn luyện.</p>")
    table("vs_prior_models");image("fig15_vs_prior_models");image("fig16_gaussian_stress")
    parts.append("<p>Blur gộp 720 dự đoán trên hai biến thể của 360 ảnh Clean. Enriched dùng các nguồn đã xuất hiện trong train. Không xếp hạng độ trễ đo trên thiết bị khác nhau. Một seed chưa đủ để ước lượng độ lệch chuẩn.</p></html>")
    (out/"Bao_cao_MSF_BlurAug.html").write_text("\n".join(parts),encoding="utf-8")


# Means / sample SD (3 seeds) copied from the earlier reports. NOT recomputed, NOT paired.
PRIOR_REPORTS={
 "EfficientNet-B0":dict(val=(97.467,0.452),test_neu_clean=(99.075,0.422),test_enriched=(89.931,1.445),test_blur_7px=(63.943,5.208),test_blur_11px=(42.738,11.49),test_glare=(97.121,1.147),test_blur=(54.103,7.506)),
 "MSF-EfficientNet-B0 (no aug)":dict(val=(97.566,0.163),test_neu_clean=(98.610,0.280),test_enriched=(87.475,0.817),test_blur_7px=(70.169,1.899),test_blur_11px=(57.583,2.666),test_glare=(94.755,5.238),test_blur=(64.004,2.276)),
 "Gated-MSF-EfficientNet-B0":dict(val=(97.856,0.446),test_neu_clean=(99.627,0.646),test_enriched=(87.623,1.692),test_blur_7px=(68.366,8.589),test_blur_11px=(42.116,6.956),test_glare=(95.343,1.186),test_blur=(56.229,7.722)),
}


def export_blur_extras(results,progressive,cfg):
    out=Path(cfg["output_dir"]); tab=out/"tables"; figs=out/"figures"
    metrics=pd.read_csv(tab/"metrics_mean_std.csv").set_index("split")
    own="MSF-EfficientNet-B0 (+BlurAug)"; rows=[]
    for split in PRIOR_REPORTS["EfficientNet-B0"]:
        row=dict(split=split)
        for name,values in PRIOR_REPORTS.items(): row[name+"_mean"],row[name+"_std"]=values[split]
        row[own+"_mean"]=float(metrics.loc[split,"macro_f1_mean"]); row[own+"_std"]=metrics.loc[split,"macro_f1_std"]
        row["delta_vs_MSF_pp"]=row[own+"_mean"]-row["MSF-EfficientNet-B0 (no aug)_mean"]
        row["delta_vs_B0_pp"]=row[own+"_mean"]-row["EfficientNet-B0_mean"]
        rows.append(row)
    save_table(tab/"vs_prior_models",rows,"Macro-F1 %. Prior rows are copied from earlier reports (not recomputed, not paired). Deltas are unpaired differences of means; with 3 seeds treat them as indicative, not significant.")
    order=list(PRIOR_REPORTS)+[own]; colors=["#425779","#008474","#9a7b2f","#c2410c"]
    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(rows)); width=.2
    for j,(name,color) in enumerate(zip(order,colors)):
        y=[r[name+"_mean"] for r in rows]; err=[(r[name+"_std"] if pd.notna(r[name+"_std"]) else 0) for r in rows]
        ax.bar(x+(j-1.5)*width,y,width,yerr=err,capsize=2,label=name,color=color)
    ax.set(xticks=x,xticklabels=[r["split"].replace("test_","") for r in rows],ylabel="Macro-F1 (%)",ylim=(0,105),
           title="Test blur is horizontal motion blur; BlurAug trains on Gaussian/defocus only")
    ax.tick_params(axis="x",rotation=20); ax.legend(fontsize=8,ncol=2); ax.grid(axis="y",alpha=.2)
    fig.tight_layout(); save_figure(fig,figs/"fig15_vs_prior_models",cfg)
    frame=pd.DataFrame(progressive); frame=frame[frame.kind=="gauss"] if len(frame) else frame
    if len(frame):
        group=frame.groupby("severity").macro_f1; m=group.mean(); sd=group.std(ddof=1)
        fig,ax=plt.subplots(figsize=(6,4)); ax.plot(m.index,m.values,"o-",color="#c2410c")
        if len(results)>1: ax.fill_between(m.index,m-sd,m+sd,alpha=.2,color="#c2410c")
        ax.set(xlabel="Gaussian sigma (px)",ylabel="Macro-F1 (%)",ylim=(0,100),title="Gaussian-blur stress (family seen in training)"); ax.grid(alpha=.2)
        fig.tight_layout(); save_figure(fig,figs/"fig16_gaussian_stress",cfg)


def export_summary(results,progressive,cfg):
    out=Path(cfg["output_dir"]); flat=[]; perclass=[]; stress=[]
    for result in results:
        seed=result["seed"]; hw=result["hardware"]
        for split,m in result["splits"].items():
            flat.append(dict(model="MSF-EfficientNet-B0 (+BlurAug)",seed=seed,split=split,best_epoch=result["best_epoch"],
                num_samples=m["num_samples"],accuracy=m["accuracy"],macro_f1=m["macro_f1"],
                macro_precision=m["macro_precision"],macro_recall=m["macro_recall"]))
            for name in CLASS_NAMES:
                perclass.append(dict(seed=seed,split=split,class_name=name,precision=m["per_class_precision"][name],
                    recall=m["per_class_recall"][name],f1=m["per_class_f1"][name],support=m["per_class_support"][name]))
            if split.startswith("test_"):
                stress.append(dict(seed=seed,split=split,macro_f1=m["macro_f1"],
                    delta_clean_f1_pp=m["macro_f1"]-result["splits"]["test_neu_clean"]["macro_f1"]))
    save_table(out/"tables/per_seed_metrics",flat,"Percent units. Check provenance and seed count before comparison.")
    save_table(out/"tables/per_class_metrics",perclass,"Precision/recall/F1 in percent; support is per-seed sample count.")
    save_table(out/"tables/stress_fixed",stress,"Blur combined is one metric over all 720 predictions, not the mean of two F1 scores.")
    save_table(out/"tables/progressive_stress",progressive)
    grouped=[]
    for split in results[0]["splits"]:
        row=dict(model="MSF-EfficientNet-B0 (+BlurAug)",split=split,num_seeds=len(results),seeds=",".join(str(r["seed"]) for r in results))
        for key in ["accuracy","macro_f1","macro_precision","macro_recall"]:
            row[key+"_mean"],row[key+"_std"]=mean_std([r["splits"][split][key] for r in results])
        grouped.append(row)
    save_table(out/"tables/metrics_mean_std",grouped,"Sample std ddof=1; N/A for one seed, not an invented zero uncertainty.")
    own=dict(model="MSF-EfficientNet-B0 (+BlurAug)",model_key="msf_efficientnet_b0_blurAug",num_seeds=len(results),
        params_m=results[0]["hardware"]["params_m"],macs_g=results[0]["hardware"]["macs_g"],
        metrics_origin="computed_this_run",hardware=results[0]["hardware"]["gpu_name"] or "CPU",
        planned_epochs=cfg["epochs"],training_history_complete=all(r["training_history_complete"] for r in results))
    aliases={"val":"val","test_neu_clean":"neu_clean","test_enriched":"enriched","test_blur":"blur","test_glare":"glare"}
    for split,alias in aliases.items():
        own[alias+"_f1_mean"],own[alias+"_f1_std"]=mean_std([r["splits"][split]["macro_f1"] for r in results])
    for key in ["gpu_latency_ms","cpu_latency_ms"]:
        values=[r["hardware"][key] for r in results if r["hardware"][key] is not None]
        own[key]=mean_std(values)[0] if values else None
    comparison=[]
    reference=Path(cfg["support_dir"])/"reference/table2_main_comparison.json"
    if reference.is_file():
        for old in json.loads(reference.read_text())["rows"]:
            row={k:old.get(k) for k in own}
            row.update(macs_g=old["flops_g"],metrics_origin="published_project_reference_NOT_recomputed",
                hardware="NVIDIA RTX 3050 Laptop (project report)")
            comparison.append(row)
    compare_b0(results,flat,perclass,progressive,comparison,own,cfg)
    comparison.append(own)
    save_table(out/"tables/comparison_with_project",comparison,
        "Old scores are published references, not recomputed. Cross-hardware latency cannot rank models. Same split/recipe improves comparability but does not establish identical training implementations.")
    save_json(out/"evaluation/all_seeds_eval.json",results)
    perclass_summary=[]
    for (split,name),group in pd.DataFrame(perclass).groupby(["split","class_name"]):
        row=dict(split=split,class_name=name,num_seeds=len(group))
        for key in ["precision","recall","f1"]: row[key+"_mean"],row[key+"_std"]=mean_std(group[key])
        row["support_per_seed"]=int(group.support.iloc[0]); perclass_summary.append(row)
    save_table(out/"tables/per_class_mean_std",perclass_summary)
    plot_aggregate(results,progressive,comparison,cfg)
    export_blur_extras(results,progressive,cfg)
    return comparison


def plot_aggregate(results,progressive,comparison,cfg):
    out=Path(cfg["output_dir"]); folder=out/"figures"
    histories=[]
    for r in results:
        p=out/f"histories/msf_efficientnet_b0_blurAug_seed{r['seed']}.csv"
        if p.exists(): histories.append(pd.read_csv(p))
    if histories:
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for h,r in zip(histories,results):
            axes[0].plot(h.epoch,h.train_loss,label=f"train s{r['seed']}")
            axes[0].plot(h.epoch,h.val_loss,"--",label=f"val s{r['seed']}")
            axes[1].plot(h.epoch,h.val_f1*100,label=f"s{r['seed']}")
            axes[2].plot(h.epoch,h.lr,label=f"s{r['seed']}")
        for ax,title in zip(axes,["Train / validation loss","Validation Macro-F1 (%)","Actual learning rate"]):
            ax.set(xlabel="Epoch",title=title);ax.legend(fontsize=7);ax.grid(alpha=.2)
        fig.tight_layout();save_figure(fig,folder/"fig04_learning_curves",cfg)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    names=[r["model"] for r in comparison]
    for ax,key,title in zip(axes,["neu_clean_f1_mean","enriched_f1_mean"],["Clean test F1 (%)","Enriched test F1 (%)"]):
        ax.bar(np.arange(len(names)),[r[key] for r in comparison],color=["#708090"]*(len(names)-1)+["#2563eb"])
        ax.set(xticks=range(len(names)),xticklabels=names,ylabel="Macro-F1 (%)",title=title,ylim=(0,100));ax.tick_params(axis="x",rotation=25)
    fig.suptitle("Reference models and MSF-EfficientNet-B0 (+BlurAug) | See seed counts in tables")
    fig.tight_layout();save_figure(fig,folder/"fig05_quality_comparison",cfg)
    fig,ax=plt.subplots(figsize=(10,4)); x=np.arange(6);width=.25
    for j,split in enumerate(["test_neu_clean","test_enriched","test_blur"]):
        values=np.array([[r["splits"][split]["per_class_f1"][name] for name in CLASS_NAMES] for r in results])
        ax.bar(x+(j-1)*width,values.mean(0),width,label=split)
    ax.set(xticks=x,xticklabels=CLASS_NAMES,ylabel="F1 (%)",ylim=(0,100));ax.tick_params(axis="x",rotation=20);ax.legend(fontsize=8)
    fig.tight_layout();save_figure(fig,folder/"fig08_per_class_f1",cfg)
    if progressive:
        frame=pd.DataFrame(progressive);fig,axes=plt.subplots(1,2,figsize=(11,4))
        for kind,ax in zip(["blur","glare"],axes):
            group=frame[frame.kind==kind].groupby("severity").macro_f1
            m=group.mean();s=group.std(ddof=1)
            ax.plot(m.index,m.values,"o-")
            if len(results)>1: ax.fill_between(m.index,m-s,m+s,alpha=.2)
            ax.set(xlabel="Blur kernel (px)" if kind=="blur" else "Glare amplitude",ylabel="Macro-F1 (%)",title=kind,ylim=(0,100));ax.grid(alpha=.2)
        fig.tight_layout();save_figure(fig,folder/"fig09_progressive_stress",cfg)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    own=comparison[-1]
    for r in comparison:
        axes[0].scatter(r["params_m"],r["neu_clean_f1_mean"],s=65,label=r["model"])
    axes[0].set(xlabel="Parameters (M)",ylabel="Clean F1 (%)",title="Published quality / size; no latency ranking");axes[0].legend(fontsize=7)
    labels=["Clean","Enriched","Blur","Glare"]
    axes[1].bar(labels,[own[k+"_f1_mean"] for k in ["neu_clean","enriched","blur","glare"]]);axes[1].set(ylabel="Macro-F1 (%)",ylim=(0,100),title="MSF-EfficientNet-B0 robustness")
    fig.tight_layout();save_figure(fig,folder/"fig12_size_quality_and_stress",cfg)

# %% Optional: benchmark the old project models on the SAME Kaggle device
def benchmark_project_references(cfg):
    """Only needed for a fair latency comparison, not for training EfficientNet."""
    if not cfg["reference_checkpoints_dir"]: return []
    source=Path(cfg["support_dir"])/"project_reference_models.py"
    if not source.is_file(): raise FileNotFoundError("Bundled reference model definitions missing")
    import importlib.util
    spec=importlib.util.spec_from_file_location("steel_project_reference_models",source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    folder=Path(cfg["reference_checkpoints_dir"]);rows=[]
    for name in ["mobilenetv2","cbam_mobilenetv2","ca_ms_mobilenetv2"]:
        files=sorted(folder.rglob(f"{name}_seed42_best.pth"))
        if len(files)!=1: raise FileNotFoundError(f"Need exactly one {name}_seed42_best.pth")
        ck=load_weights(files[0]);model=module.build_reference_model(ck["model_name"],ck["model_kwargs"])
        model.load_state_dict(ck["model_state_dict"],strict=True)
        for key in ck["model_state_dict"]:
            if not torch.isfinite(ck["model_state_dict"][key]).all(): raise ValueError("Non-finite reference weights")
        hw=benchmark_model(model,cfg)
        rows.append(dict(model=name,checkpoint_sha256=sha256_file(files[0]),**hw))
        del model,ck
    best=sorted((Path(cfg["output_dir"])/"checkpoints").glob("*_best.pth"))
    if best:
        ck=load_weights(best[0]);model=MSFEfficientNetSteel(**ck["model_kwargs"]);model.load_state_dict(ck["model_state_dict"])
        rows.append(dict(model="msf_efficientnet_b0_blurAug",checkpoint_sha256=sha256_file(best[0]),**benchmark_model(model,cfg)))
    save_table(Path(cfg["output_dir"])/"tables/same_device_latency",rows,
        "All models remeasured in this session, FP32 batch 1, same warmup/runs/CPU threads. Excludes preprocessing.")
    return rows


def runtime_metadata(cfg):
    packages={}
    for name in ["torch","torchvision","numpy","pandas","opencv-python-headless","opencv-python","scikit-learn","matplotlib","thop"]:
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    vendor=Path(cfg["support_dir"])/"vendor/THOP_VERSION.txt"
    return dict(python=sys.version,platform=platform.platform(),packages=packages,
        bundled_thop_version="0.1.1.post2209072238" if vendor.exists() else None,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        cpu_threads=torch.get_num_threads(),model="torchvision MSF-EfficientNet-B0, MSF features [3,5,8], six-class head",
        pretrained=False,metric_units="evaluation percent; training history fractions",config=cfg,
        recipe_note="Explicit intended warmup/cosine schedule; historical project scheduler execution not verified.",
        limitation="Published reference scores were not reevaluated unless explicitly stated; GPU latency cannot be compared across hardware.")


def write_inference_example(out):
    code='''"""Load your own MSF-EfficientNet-B0 best checkpoint; run from the exported bundle."""
from pathlib import Path
import cv2
import torch
from msf_blur_steel import MSFEfficientNetSteel, fusion, CLASS_NAMES

def predict(image_path, checkpoint_path, device="cpu"):
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    model=MSFEfficientNetSteel(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"],strict=True);model.eval()
    gray=cv2.imread(str(image_path),cv2.IMREAD_GRAYSCALE)
    if gray is None: raise ValueError("Cannot read image")
    gray=cv2.resize(gray,(224,224),interpolation=cv2.INTER_LINEAR)
    a=fusion(gray,checkpoint["input_mode"])
    x=torch.from_numpy(a).permute(2,0,1).float()/255
    x=(x-torch.tensor(checkpoint["norm_mean"]).view(3,1,1))/torch.tensor(checkpoint["norm_std"]).view(3,1,1)
    with torch.inference_mode(): probs=model(x.unsqueeze(0).to(device)).softmax(1)[0].cpu()
    return {name:float(probs[i]) for i,name in enumerate(CLASS_NAMES)}
'''
    (out/"predict_example.py").write_text(code)


def write_run_report(results,cfg):
    out=Path(cfg["output_dir"])
    lines=["# MSF-EfficientNet-B0: bao cao thuc nghiem", "",
        "MSF-EfficientNet-B0 (+BlurAug) học từ đầu, có augmentation nhòe Gaussian/defocus khi huấn luyện. Ba mức 28, 14 và 7 được chiếu về 96 kênh, gộp ở 7 × 7 và trộn thành 256 kênh.",
        f"So seed da danh gia: {len(results)}; ke hoach: {cfg['seeds']}; epochs theo cau hinh: {cfg['epochs']}.",
        "", "## Du lieu va giao thuc",
        "Dung nguyen split du an. Train 6.600 mau tao tu 1.938 anh goc; val 342; clean test 360; enriched test 210.",
        "Gray + CLAHE + bilateral/Sobel; mean/std chi tinh tu train. Augmentation chinh xac theo manifest, khong chia lai.",
        "Test blur 7/11 px va glare 0.35 la bien doi cua clean test, khong phai nguon du lieu doc lap.",
        "", "## Ket qua", ""]
    table=out/"tables/metrics_mean_std.md"
    if table.exists(): lines.append(table.read_text())
    lines += ["", "## So sanh va gioi han",
        "- Xem tables/comparison_with_project.csv. So lieu cu duoc danh dau published_project_reference_NOT_recomputed.",
        "- Khong ket luan model nhanh hon dua tren latency RTX 3050 cu va GPU Kaggle khac nhau.",
        "- Neu can so toc do, cung cap checkpoint cu va xem tables/same_device_latency.csv.",
        "- Do lech chuan dung ddof=1; chi mot seed thi de trong/N/A, khong ghi thanh do on dinh 0.",
        "- Chi chon checkpoint bang validation; test khong duoc dung de dieu chinh hyperparameter.",
        "- Khong co lop khong-loi. Grad-CAM la minh hoa, chua phai danh gia localization.",
        "- BlurAug: Gaussian/defocus tren anh xam truoc CLAHE/Sobel, xac suat 0.5 moi mau; val van sach (chon checkpoint tren val sach). Test blur 7/11 px la nhoe chuyen dong ngang, khong dung khi huan luyen.",
        "- Chua co doi chung B0 + BlurAug: khong the tach hieu qua cua MSF khoi hieu qua cua augmentation neu thieu.",
        "- Khong tu tao ablation kien truc hoac CA profiles cho MSF-EfficientNet-B0: cac thi nghiem do khong ap dung.",
        "", "## File de viet bao cao",
        "- config.json, environment.json, normalization.json: cau hinh va moi truong.",
        "- histories/: log tung epoch va thong tin checkpoint tot nhat.",
        "- tables/: CSV, JSON, Markdown; predictions/: du doan tung anh va xac suat 6 lop.",
        "- figures/: PNG va PDF; evaluation/: ket qua seed, ROC/PR, embedding.",
        "- checkpoints/*_best.pth de inference; *_last.pth de resume epoch da luu.",
        "", "Khong su dung file last/resume tu nguon khong tin cay: chung chua Python/NumPy RNG state."]
    render_report(out,results,cfg)
    (out/"REPORT_MSF_EFFICIENTNET_B0_BLURAUG.md").write_text("\n".join(lines)+"\n")


def run_pipeline(cfg,prepared_data=None):
    cfg=copy.deepcopy(cfg);out=Path(cfg["output_dir"]);out.mkdir(parents=True,exist_ok=True)
    if cfg["pretrained"]: raise ValueError("This benchmark uses weights=None. Use a separately named experiment for pretraining.")
    if cfg["task"] not in ["prepare","train","evaluate"]: raise ValueError("task must be prepare, train, or evaluate")
    if cfg["epochs"]<=0 or cfg["batch_size"]<2: raise ValueError("Invalid epochs/batch_size")
    if len(cfg["seeds"])!=len(set(cfg["seeds"])) or not cfg["seeds"]: raise ValueError("Seeds must be unique and nonempty")
    if not cfg["strict_official_data"] and not cfg["allow_test_data"]:
        raise ValueError("Nonofficial data is only allowed in explicitly labeled development tests")
    if cfg["require_gpu"] and not torch.cuda.is_available() and cfg["task"]!="prepare":
        raise RuntimeError("Enable a Kaggle GPU in Session options before training. No silent CPU run.")
    started=time.monotonic();deadline=started+3600*cfg["max_session_hours"] if cfg["max_session_hours"]>0 else None
    results=[];progressive=[]
    try:
        save_json(out/"config.json",cfg);save_json(out/"environment.json",runtime_metadata(cfg))
        versions=runtime_metadata(cfg)["packages"]
        (out/"requirements_runtime.txt").write_text("\n".join(f"{name}=={version}" for name,version in sorted(versions.items()))+"\n")
        architecture=MSFEfficientNetSteel(**model_kwargs(cfg))
        (out/"model_architecture.txt").write_text(str(architecture)+"\n\nParameters: "+str(sum(p.numel() for p in architecture.parameters()))+"\n")
        del architecture
        save_json(out/"run_status.json",dict(state="preparing",planned_seeds=cfg["seeds"]))
        support=Path(cfg["support_dir"])
        if support.exists():
            for name in ["msf_blur_steel.py","project_reference_models.py","01_Train_MSF_EfficientNetB0_Kaggle.ipynb"]:
                if (support/name).exists(): shutil.copy2(support/name,out/name)
            shutil.copytree(support/"baseline_b0",out/"baseline_b0",dirs_exist_ok=True)
            if (support/"reference").exists(): shutil.copytree(support/"reference",out/"published_reference",dirs_exist_ok=True)
            if (support/"vendor").exists(): shutil.copytree(support/"vendor",out/"vendor",dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
            for name in ["DATA_PROVENANCE.json","LICENSE_PROJECT_REFERENCE.txt"]:
                if (support/name).exists(): shutil.copy2(support/name,out/name)
        data=prepared_data if prepared_data is not None else prepare_data(cfg)
        save_json(out/"config.json",cfg);plot_data(data,cfg);write_inference_example(out)
        if cfg["task"]=="prepare":
            save_json(out/"run_status.json",dict(state="DATA_READY",training_started=False))
            return data
        for seed in cfg["seeds"]:
            if cfg["task"]=="train":
                complete=train_one_seed(seed,data,cfg,deadline)
                if not complete:
                    save_json(out/"run_status.json",dict(state="PARTIAL_RESUMABLE",seed=seed,
                        message="Training not complete. Do not use this as an 80-epoch benchmark.",evaluated_seeds=[r["seed"] for r in results]))
                    break
            result,raw,prog=evaluate_one_seed(seed,data,cfg)
            results.append(result);progressive.extend(prog)
            plot_evaluation(result,raw,cfg);export_summary(results,progressive,cfg);write_run_report(results,cfg)
            del raw;gc.collect();package_results(out)
            if deadline and time.monotonic()>=deadline: break
        if results:
            benchmark_project_references(cfg)
        current=json.loads((out/"run_status.json").read_text())
        complete=len(results)==len(cfg["seeds"])
        if current.get("state")!="PARTIAL_RESUMABLE":
            save_json(out/"run_status.json",dict(state="COMPLETE" if complete else "PARTIAL_RESUMABLE",
                planned_seeds=cfg["seeds"],evaluated_seeds=[r["seed"] for r in results],
                task=cfg["task"],official_data=cfg["strict_official_data"],
                training_history_complete=all(r["training_history_complete"] for r in results),
                development_test=cfg["allow_test_data"],elapsed_seconds=time.monotonic()-started))
        if results: write_run_report(results,cfg)
        return results
    except BaseException as exc:
        (out/"error_traceback.txt").write_text(traceback.format_exc())
        save_json(out/"run_status.json",dict(state="FAILED_OR_INTERRUPTED",error=repr(exc),
            message="Only epochs saved to *_last.pth can be resumed."))
        raise
    finally:
        package_results(out)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True,help="JSON configuration")
    args=parser.parse_args()
    cfg=default_config();cfg.update(json.loads(Path(args.config).read_text()))
    run_pipeline(cfg)
