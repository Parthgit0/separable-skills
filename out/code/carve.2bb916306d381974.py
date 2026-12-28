"""Zero-gradient MLP carving for a dense Qwen2 model on MLX."""
import json, csv, random, re, sys, time, ast
import numpy as np, mlx.core as mx, mlx.nn as nn
from mlx_lm import load, batch_generate
MODEL = "models/qwen1.5b-8bit"
SYS_MATH = " Think step by step, then end with 'Answer: <number>'."
SYS_TRIV = " Answer with just the name."

# ---------- data (donor and eval rows never overlap) ----------
def jl(p): return [json.loads(l) for l in open(p)]
def gsm(split): return [dict(q=r["question"] + SYS_MATH, a=r["answer"].split("####")[1].strip().replace(",", "")) for r in jl(f"data/gsm_{split}.jsonl")]
FACT = {"capital","capital of","country","author","director","composer","producer","screenwriter","place of birth","father","mother"}
def popqa():
    rows = [r for r in csv.DictReader(open("data/popqa.tsv"), delimiter="\t") if r["prop"] in FACT]
    rows.sort(key=lambda r: -int(r["s_pop"]))
    rows = rows[:1600]; random.Random(0).shuffle(rows)
    don, ev = rows[:800], rows[800:]
    subj = {r["subj"].lower() for r in don}
    ev = [r for r in ev if r["subj"].lower() not in subj]
    f = lambda r: dict(q=r["question"] + SYS_TRIV, a=ast.literal_eval(r["possible_answers"]), prop=r["prop"])
    return [f(r) for r in don], [f(r) for r in ev]
def dolly():
    rows = [r for r in jl("data/dolly.jsonl") if 100 < len(r["response"]) < 1500 and not r["context"]]
    random.Random(0).shuffle(rows); return rows

# ---------- model ----------
def chat(tok, q): return tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, return_dict=False)
def gen(model, tok, qs, n, bs=48):
    """Greedy, continuously batched: a finished answer frees its slot at once."""
    return batch_generate(model, tok, [chat(tok, q) for q in qs], max_tokens=n, verbose=False, completion_batch_size=bs, prefill_batch_size=16).texts
class Tap(nn.Module):
    """Wraps an MLP and hands (h, y) to a callback."""
    def __init__(s, m, cb): super().__init__(); s.m, s.cb = m, cb
    def __call__(s, x):
        h = nn.silu(s.m.gate_proj(x)) * s.m.up_proj(x); y = s.m.down_proj(h); s.cb(h, y); return y
class Slim(nn.Module):
    """MLP with only the kept neurons physically present."""
    def __init__(s, gate, up, W): super().__init__(); s.gate_proj, s.up_proj, s.W = gate, up, W
    def __call__(s, x): return (nn.silu(s.gate_proj(x)) * s.up_proj(x)) @ s.W.T
def slice_rows(q, idx):
    n = nn.QuantizedLinear(q.weight.shape[1] * 32 // q.bits, len(idx), False, q.group_size, q.bits)
    n.weight, n.scales, n.biases = q.weight[idx], q.scales[idx], q.biases[idx]; return n
def dense(q): return mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits)

def forward_tokens(model, seqs, cbs):
    """Run each sequence with taps on the layers in cbs ({layer: callback}), stopping after the last one."""
    full = model.model.layers; mlps = {i: full[i].mlp for i in cbs}
    try:
        for i in cbs: full[i].mlp = Tap(mlps[i], cbs[i])
        model.model.layers = full[:max(cbs) + 1]
        for s in seqs: model.model(mx.array(s)[None]); mx.eval([c.state() for c in cbs.values()])
    finally:
        model.model.layers = full
        for i, m in mlps.items(): full[i].mlp = m
SKIP = 24   # default system prompt, identical in every sequence (asserted in run.py)
class Energy:
    def __init__(s): s.e, s.n = mx.zeros(()), 0
    def __call__(s, h, y): h = h[0, SKIP:].astype(mx.float32); s.e = s.e + (h * h).sum(0); s.n += h.shape[0]
    def state(s): return s.e
class Gram:
    def __init__(s, idx): s.i = idx; s.A = s.B = s.yy = mx.zeros(())
    def __call__(s, h, y):
        h = h[0, SKIP:][:, s.i].astype(mx.float32); y = y[0, SKIP:].astype(mx.float32)
        s.A = s.A + h.T @ h; s.B = s.B + h.T @ y; s.yy = s.yy + (y * y).sum()
    def state(s): return [s.A, s.B, s.yy]

def slim_model(model, masks, fit, held, alpha=0.05):
    """Refit each down_proj by ridge toward the original weights, from the intact parent's activations.
    Layers go in chunks to bound memory. Returns new MLPs and per-layer held-out rel error (before, after)."""
    new, rel, L, k = [], [], len(model.layers), len(masks[0])
    chunk = max(1, min(L, int(1.0e9 / (2 * 4 * k * k + 1))))
    def err(W, g): return max(0., float((g.yy - 2 * (W.T * g.B).sum() + ((W @ g.A) * W).sum()) / g.yy)) ** .5
    for s0 in range(0, L, chunk):
        ls = range(s0, min(L, s0 + chunk))
        G = {l: Gram(mx.array(masks[l])) for l in ls}; forward_tokens(model, fit, G)
        H = {l: Gram(mx.array(masks[l])) for l in ls}; forward_tokens(model, held, H)
        for l in ls:
            mlp, g, h = model.layers[l].mlp, G.pop(l), H.pop(l); idx = g.i
            W0 = dense(mlp.down_proj)[:, idx].astype(mx.float32)
            A = np.array(g.A).astype(np.float64); lam = alpha * np.trace(A) / k
            R = np.array(g.B).astype(np.float64) + lam * np.array(W0).astype(np.float64).T
            A[np.diag_indices(k)] += lam
            W = mx.array(np.linalg.solve(A, R).T.astype(np.float32))
            rel.append((err(W0, h), err(W, h)))
            new.append(Slim(slice_rows(mlp.gate_proj, idx), slice_rows(mlp.up_proj, idx), W.astype(mx.float16)))
            mx.eval(new[-1].parameters())
        mx.clear_cache()
    return new, np.array(rel)

# ---------- grading ----------
def ok_math(t, a):
    """First or last number after the final 'Answer:'/'FINAL:'/boxed marker; no marker (cut off, looping) = wrong."""
    p = re.split(r"[Aa]nswer\W*:|FINAL\W*:|\\boxed", t)
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+", p[-1]) if len(p) > 1 else []
    try: return any(abs(float(x.replace(",", "")) - float(a)) < 1e-6 for x in m[:1] + m[-1:])
    except ValueError: return False
def ok_triv(t, a):
    n = lambda s: " " + re.sub(r"[^\w]+", " ", s.lower()).strip() + " "
    return any(n(x) in n(t) for x in a)
