"""Run logging: one JSON line per run in out/runs.jsonl, deleted-neuron masks in out/masks/, code snapshots in out/code/."""
import json, os, time, hashlib, shutil, platform, importlib.metadata as md
import numpy as np
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None
def snapshot():
    d = {}; os.makedirs("out/code", exist_ok=True)
    for f in sorted(x for x in os.listdir(".") if x.endswith(".py")):
        d[f] = sha(f); q = f"out/code/{f[:-3]}.{d[f]}.py"
        if not os.path.exists(q): shutil.copy(f, q)
    return d
def save_mask(name, masks):
    m = np.stack([np.asarray(x).reshape(-1) > 0 for x in masks]); p = f"out/masks/{name}.npz"
    np.savez_compressed(p, packed=np.packbits(m, axis=1), shape=np.array(m.shape), kept_per_layer=m.sum(1)); return p, sha(p)
def load_mask(p): z = np.load(p); return np.unpackbits(z["packed"], axis=1)[:, :z["shape"][1]].astype(bool)
def log(**k):
    k = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), host=platform.machine(), versions={p: md.version(p) for p in ("mlx", "mlx-lm", "transformers", "numpy")}, code=snapshot(), **k)
    with open("out/runs.jsonl", "a") as f: f.write(json.dumps(k) + "\n")
