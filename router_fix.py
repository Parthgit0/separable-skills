"""Correct the uncut router for what was deleted. Rules: out/PLAN_router.md
usage: router_fix.py check | <model>:<fix|scram> | <model>:replay   (model e.g. logicB_0.3) writes out/router/"""
from phantom import *
from phantom_score import table
class Router(nn.Module):
    def __init__(s, r, bias): super().__init__(); s.r = r; s.b = mx.array(bias.astype(np.float32)); s.top_k = r.top_k
    def layer(s, x): z = s.r.layer(x); return z + s.b.astype(z.dtype)
    def __call__(s, x):
        z = s.layer(x); i = mx.argpartition(z, kth=-s.top_k, axis=-1)[..., -s.top_k:]
        return i, mx.softmax(mx.take_along_axis(z, i, axis=-1), precise=True, axis=-1)
def bias(name, kind):
    b = np.log(np.maximum(1 - table(name), .01)); r = np.random.default_rng(4321)
    return b * 0 if kind == "zero" else np.stack([r.permutation(x) for x in b]) if kind == "scram" else b
if __name__ == "__main__":
    os.makedirs("out/router", exist_ok=True); mx.set_cache_limit(int(4e7)); model, tok = load(carve.MODEL); B = [l.block_sparse_moe for l in model.layers]; sw = [b.switch_mlp for b in B]; ro = [b.router for b in B]
    def setup(name, kind):
        for l, b, s, r, v in zip(model.layers, B, sw, ro, bias(name, kind)): l.block_sparse_moe = b; b.switch_mlp = s; b.router = Router(r, v)
        return runlog.load_mask(f"out/masks/granite_{name}.npz").reshape(len(B), E, H)
    for a in sys.argv[1:]:
        t0 = time.time()
        if a == "check":
            M = setup("logic_0.3", "zero"); install_moe(model, sw, [m.astype(np.float16) for m in M]); L = [x for x in json.load(open("out/moe_logic_0.3.json")) if x["suite"] == "logic1w"][:24]
            o = gen8(model, tok, [x["q"] for x in L], 12); print("strength 0 equals saved:", sum(p == x["out"] for p, x in zip(o, L)), "/", len(L)); b = bias("logic_0.3", "fix"); print("bias: mean", b.mean().round(2), "min", b.min().round(2), "floored", (b < -4.6).mean().round(3)); continue
        name, kind = a.split(":"); p = f"out/router/{name}__{kind}." + ("npz" if kind == "replay" else "json")
        if os.path.exists(p): continue
        M = setup(name, "fix" if kind == "replay" else kind)
        if kind != "replay":
            install_moe(model, sw, [m.astype(np.float16) for m in M]); L = json.load(open(f"out/moe_{name}.json"))
            for x in L: x["ok_normal"] = x.pop("ok"); x["out_normal"] = x.pop("out"); x["hit_normal"] = x.pop("hit_limit"); x.pop("n_tok")
            answer(model, tok, L); annotate(tok, L); json.dump(L, open(p + ".tmp", "w")); os.replace(p + ".tmp", p); report(f"{name}:{kind}", L, t0)
            runlog.log(model=carve.MODEL, stage="router", selector=name, version=kind, results=p, results_sha=runlog.sha(p), plan_sha=runlog.sha("out/PLAN_router.md"), mask=f"out/masks/granite_{name}.npz", bias=bias(name, kind).round(4).tolist(), summary=summary(L), secs=time.time() - t0)
        else:                                            # GSM8K answers of the corrected model, routes recorded
            L = [x for x in json.load(open(f"out/router/{name}__fix.json")) if x["suite"] == "gsm"]; pr = [Probe(b, m.astype(np.float16)) for b, m in zip(B, M)]; R = {k: [] for k in F}; span = []; c = 0
            for l, q in zip(model.layers, pr): l.block_sparse_moe = q
            for x in L:
                u = list(chat(tok, x["q"])); s = u + tok.encode(x["out"], add_special_tokens=False); model(mx.array(s)[None]); v = [mx.stack([q.rec[j] for q in pr], 1)[:len(s) - 1] for j in range(len(F))]; mx.eval(v)
                for k, z in zip(F, v): R[k].append(np.array(z))
                span.append((c, c + len(u) - 1, c + len(s) - 1)); c += len(s) - 1
            np.savez_compressed(p, span=np.array(span), **{k: np.concatenate(v) for k, v in R.items()}); runlog.log(model=carve.MODEL, stage="router_replay", selector=name, results=p, secs=time.time() - t0); print(a, f"{time.time()-t0:.0f}s", flush=True)
