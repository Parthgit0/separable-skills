"""Physically remove deleted expert neurons from Granite 4.0 H Tiny and save a smaller standalone model.
pack.py build <mask.npz> <outdir> | verify <outdir> <mask.npz> | bench <dir> | eval <outdir> <name> | ask <outdir> "question"
Each expert's kept neurons are stored in 64-wide slots; a word gathers only the slots of its 6 experts.
gate/up rows keep their original 4-bit values exactly; down columns must be regrouped, so they are re-stored at 8-bit."""
import sys, json, os, time, shutil, glob
import numpy as np, mlx.core as mx, mlx.nn as nn
from mlx_lm import load, batch_generate
from mlx_lm.utils import load_tokenizer
from mlx_lm.models import granitemoehybrid as G
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort, swiglu
SRC, W, E, H, D = "models/granite4-h-tiny-4bit", 64, 64, 512, 1536
class PackedMoE(nn.Module):
    def __init__(s, router, n, m):   # n real slots + 1 empty slot; m = most slots any word can need in this layer
        super().__init__(); s.router = router; s._m = m; q = lambda r, c, b: dict(w=mx.zeros((n + 1, r, c * b // 32), mx.uint32), s=mx.zeros((n + 1, r, c // 64), mx.bfloat16), b=mx.zeros((n + 1, r, c // 64), mx.bfloat16))
        s.gate, s.up, s.down = q(W, D, 4), q(W, D, 4), q(D, W, 8); s.table = mx.zeros((E, H // W), mx.int32)
    def __call__(s, x):
        ids, g = s.router(x); t = s.table[ids]; B = t.shape[:-2]; t = t.reshape(*B, -1)
        g = mx.broadcast_to(g[..., None], (*g.shape, H // W)).reshape(*B, -1)
        o = mx.argsort(t, axis=-1)[..., :s._m]; t = mx.take_along_axis(t, o, -1); g = mx.take_along_axis(g, o, -1)   # empty slot sorts last
        z = mx.expand_dims(x, (-2, -3)); srt = t.size >= 64; i, inv = t, None
        if srt: z, i, inv = _gather_sort(z, t)
        f = lambda v, p, b: mx.gather_qmm(v, p["w"], p["s"], p["b"], rhs_indices=i, transpose=True, group_size=64, bits=b, sorted_indices=srt)
        y = f(swiglu(f(z, s.gate, 4), f(z, s.up, 4)), s.down, 8)
        y = (_scatter_unsort(y, inv, t.shape) if srt else y).squeeze(-2)
        return (y * g[..., None]).sum(axis=-2)
def pack_layer(moe, keep):
    sw = moe.switch_mlp; slots = [(e, r[j:j + W]) for e in range(E) for r in [np.flatnonzero(keep[e])] for j in range(0, len(r), W)]; n = len(slots)
    cnt = np.array([-(-int(k) // W) for k in keep.sum(1)]); p = PackedMoE(moe.router, n, max(1, int(np.sort(cnt)[-6:].sum())))
    tab = np.full((E, H // W), n, np.int32); seen = np.zeros(E, int)
    for i, (e, _) in enumerate(slots): tab[e, seen[e]] = i; seen[e] += 1
    p.table = mx.array(tab); ei = np.repeat([e for e, _ in slots], W).reshape(n, W); ri = np.stack([np.pad(r, (0, W - len(r))) for _, r in slots]); live = np.stack([np.arange(W) < len(r) for _, r in slots])
    e_, r_, lv = mx.array(ei), mx.array(ri), mx.array(live); zero = lambda a: mx.concatenate([a, mx.zeros((1, *a.shape[1:]), a.dtype)])
    for name, q in (("gate", sw.gate_proj), ("up", sw.up_proj)):
        setattr(p, name, {k: zero(mx.where(lv[..., None], a[e_, r_], mx.zeros((), a.dtype))) for k, a in (("w", q.weight), ("s", q.scales), ("b", q.biases))})
    q = sw.down_proj; full = mx.dequantize(q.weight, q.scales, q.biases, q.group_size, q.bits).astype(mx.float32)      # (E, D, H)
    cols = mx.where(lv[..., None], full.transpose(0, 2, 1)[e_, r_], 0.0).transpose(0, 2, 1); w, sc, b = mx.quantize(cols, 64, 8)
    p.down = dict(w=zero(w), s=zero(sc.astype(q.scales.dtype)), b=zero(b.astype(q.scales.dtype))); mx.eval(p.parameters()); return p, n
def load_any(path):
    if not os.path.exists(f"{path}/packed.json"): return load(path)
    c = json.load(open(f"{path}/config.json")); pk = json.load(open(f"{path}/packed.json")); m = G.Model(G.ModelArgs.from_dict(c)); wt = mx.load(f"{path}/model.safetensors")
    for l, (n, k) in zip(m.layers, pk["layers"]): l.block_sparse_moe = PackedMoE(l.block_sparse_moe.router, n, k)
    nn.quantize(m, 64, 4, class_predicate=lambda p, x: ({"group_size": 64, "bits": 8} if p.endswith("router.layer") else True) if f"{p}.scales" in wt else False)
    m.load_weights(list(wt.items()), strict=True); mx.eval(m.parameters()); m.eval(); return m, load_tokenizer(path)
def chat(tok, q): return tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True, return_dict=False)
if __name__ == "__main__":
    import runlog; cmd, *a = sys.argv[1:]; t0 = time.time(); mx.set_cache_limit(int(2e8))
    if cmd == "build":
        model, _ = load(SRC, lazy=True); keep = runlog.load_mask(a[0]).reshape(-1, E, H); os.makedirs(a[1], exist_ok=True); info = []
        for l, k in zip(model.layers, keep): p, n = pack_layer(l.block_sparse_moe, k); l.block_sparse_moe = p; info.append((n, p._m)); mx.clear_cache()
        from mlx.utils import tree_flatten
        mx.save_safetensors(f"{a[1]}/model.safetensors", dict(tree_flatten(model.parameters())), metadata=dict(format="mlx"))
        for f in glob.glob(f"{SRC}/*"):
            if os.path.basename(f) in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "vocab.json", "merges.txt", "generation_config.json", "added_tokens.json"): shutil.copy(f, a[1])
        json.dump(dict(source=SRC, mask=a[0], slot_width=W, layers=info, neurons_kept=int(keep.sum()), neurons_total=int(keep.size)), open(f"{a[1]}/packed.json", "w")); shutil.copy("pack.py", a[1])
        sz = [os.path.getsize(f"{x}/model.safetensors") / 1e9 for x in (SRC, a[1])]; r = dict(gb_before=sz[0], gb_after=sz[1], slots_mean=float(np.mean([n for n, _ in info])), max_slots_per_word=[m for _, m in info]); print(r); runlog.log(stage="pack", model=a[1], mask=a[0], result=r, secs=time.time() - t0)
    elif cmd == "bench":
        model, tok = load_any(a[0]); mem = mx.get_active_memory() / 1e9; q = "Tom has 3 boxes with 12 pens each. He gives away 7 pens and buys 2 packs of 5. How many pens does he have? Work it out in stages, and finish with 'Result: <number>'."
        batch_generate(model, tok, [chat(tok, q)], max_tokens=20, verbose=False); r = dict(weights_gb=mem)
        for b in (1, 6):
            v = []
            for _ in range(3):
                t = time.time(); o = batch_generate(model, tok, [chat(tok, q)] * b, max_tokens=120, verbose=False, completion_batch_size=b, prefill_batch_size=2, prefill_step_size=64); v.append(sum(len(tok.encode(x, add_special_tokens=False)) for x in o.texts) / (time.time() - t))
            r[f"tok_s_batch{b}"] = [round(x, 1) for x in v]
        r["peak_gb"] = mx.get_peak_memory() / 1e9; print(a[0], r); print("   ", o.texts[0][-90:].replace("\n", " ")); runlog.log(stage="bench", model=a[0], result=r)
    elif cmd == "ask": model, tok = load_any(a[0]); print(batch_generate(model, tok, [chat(tok, a[1])], max_tokens=400, verbose=False).texts[0])
    elif cmd == "verify":
        X = [x["q"] + "" for x in json.load(open("out/moe_base.json")) if x["ok"]][::24]; out = []
        for which in ("masked", "packed"):
            if which == "masked":
                import moe; model, tok = load(SRC); k = runlog.load_mask(a[1]).reshape(-1, E, H).astype(np.float16); moe.install_moe(model, [l.block_sparse_moe.switch_mlp for l in model.layers], k)
            else: model, tok = load_any(a[0])
            Y = [np.array(model(mx.array(chat(tok, q))[None])[0].astype(mx.float32)) for q in X]; out.append(Y); del model; mx.clear_cache()
        r = dict(prompts=len(X), logit_rel_diff=float(np.mean([np.linalg.norm(p - q) / np.linalg.norm(p) for p, q in zip(*out)])), same_top_token=float(np.mean(np.concatenate([p.argmax(-1) == q.argmax(-1) for p, q in zip(*out)])))); print(r); runlog.log(stage="verify", model=a[0], mask=a[1], result=r)
    elif cmd == "eval":
        import moe; from moe import answer, annotate, report, summary, SET
        model, tok = load_any(a[0]); L = [x for x in json.load(open("out/moe_base.json")) if x["ok"]]
        for x in L: x.pop("out"); x.pop("ok")
        answer(model, tok, L); annotate(tok, L); p = f"out/packed_{a[1]}.json"; json.dump(L, open(p, "w")); report("PACKED " + a[1], L, t0)
        ref = json.load(open(f"out/moe_{a[1]}.json")); same = {s: [sum(x["ok"] == y["ok"] for x, y in zip(L, ref) if x["suite"] == s), sum(x["out"] == y["out"] for x, y in zip(L, ref) if x["suite"] == s), sum(x["suite"] == s for x in L)] for s in ("logic1w", "sums", "gsm", "trivia")}
        print("vs masked [same verdict, identical text, n]", same); runlog.log(stage="packed_eval", model=a[0], results=p, summary=summary(L), vs_masked=same, settings=SET(), secs=time.time() - t0)
