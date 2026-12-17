"""Versioned, simulator-independent protocol for Phase 13 actor warm-start."""
import hashlib
import json
from pathlib import Path
import numpy as np

MODES = ("scratch", "warm", "residual")
VERSION = "matched-ppo-actor-v1"
ARCH = [128, 128]


def sha256(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def normalize_features(features, mean, scale):
    x=np.asarray(features,dtype=np.float32)
    mean=np.asarray(mean,dtype=np.float32);scale=np.asarray(scale,dtype=np.float32)
    if x.shape[-1:]!=mean.shape or mean.shape!=scale.shape or not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid feature normalization")
    return np.clip((x-mean)/scale,-10.,10.).astype(np.float32)


def stats_for_train(features):
    x=np.asarray(features,dtype=np.float32)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError("Invalid train features")
    return x.mean(0),np.maximum(x.std(0),.05)


def checkpoint_steps(total, interval, n_steps):
    if min(total,interval,n_steps)<1 or total%n_steps or interval%n_steps:
        raise ValueError("Total and checkpoint interval must be multiples of rollout length")
    return [0]+list(range(interval,total,interval))+[total]


def validate_disjoint(train_seed,train_count,eval_seed,eval_count):
    if min(train_seed,eval_seed)<0 or min(train_count,eval_count)<1:
        raise ValueError("Invalid scenario range")
    if max(train_seed,eval_seed)<min(train_seed+train_count,eval_seed+eval_count):
        raise ValueError("Training and evaluation scenario seeds overlap")


def init_metadata_valid(meta, encoder_sha, seed):
    if meta.get("version")!=VERSION or meta.get("encoder_sha256")!=encoder_sha or meta.get("seed")!=seed:
        raise ValueError("Initial actor/encoder or training seed mismatch")
    if meta.get("feature_dim",0)<5:raise ValueError("Invalid actor feature dimension")
