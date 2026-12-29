"""Test 2b: router record of the math half on twin questions (need a fact / told the city), with its own answers replayed.
usage: halves_probe.py math_0.3 mathB_0.3 ...   writes out/halves/probe_<name>.npz; same fields as phantom.py, sequences = need 0..95 then told 0..95"""
from phantom import *
if __name__ == "__main__":
    mx.set_cache_limit(int(2e8)); mx.set_wired_limit(int(4.6e9)); model, tok = load(carve.MODEL); org = [l.block_sparse_moe for l in model.layers]
    for name in sys.argv[1:]:
        p = f"out/halves/probe_{name}.npz"
        if os.path.exists(p): continue
        t0 = time.time(); X = [x for t in ("need", "told") for x in json.load(open(f"out/halves/{name}__{t}.json"))]; M = runlog.load_mask(f"out/masks/granite_{name}.npz").reshape(len(org), E, H)
        pr = [Probe(m, k.astype(np.float16)) for m, k in zip(org, M)]; R = {k: [] for k in F + ("tid", "logp", "hit", "seq")}; span = []; c = 0
        for l, q in zip(model.layers, pr): l.block_sparse_moe = q
        for x in X:
            u = list(chat(tok, x["q"])); o = tok.encode(x["out"], add_special_tokens=False); A = len(u) - 1; T = A + len(o); y = model(mx.array(u + o)[None])[0, A:T].astype(mx.float32)
            w = y - mx.logsumexp(y, axis=-1, keepdims=True); t = mx.array(o); v = [mx.stack([q.rec[j] for q in pr], 1)[:T] for j in range(len(F))]; r = (t, mx.take_along_axis(w, t[:, None], -1)[:, 0], w.argmax(-1) == t); mx.eval(v, r)
            for k, z in zip(F + ("tid", "logp", "hit"), (*v, *r)): R[k].append(np.array(z))
            R["seq"].append(np.array((u + o)[:T])); span.append((c, c + A, c + T)); c += T
        for l, m in zip(model.layers, org): l.block_sparse_moe = m
        R = {k: np.concatenate(v) for k, v in R.items()}; np.savez_compressed(p, span=np.array(span), **R)
        runlog.log(model=carve.MODEL, stage="halves_probe", selector=name, results=p, results_sha=runlog.sha(p), same_token=float(R["hit"].mean()), secs=time.time() - t0); print(name, "same token", R["hit"].mean(), f"{time.time()-t0:.0f}s", flush=True)
