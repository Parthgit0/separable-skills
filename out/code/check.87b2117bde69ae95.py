from carve import *
from run import *
assert ok_math("so 3.\nAnswer: James runs a total of 1,540 meters", "1540") and ok_math("**Answer:** $5.00", "5") and ok_math("\\boxed{-8}", "-8")
assert ok_math("Answer: 36 got a final grade of B","36") and ok_math("Answer: spends $75.00 over 30 days","75")
assert not ok_math("the total is 540", "540") and not ok_math("Answer: 54", "540")
for w in ("math_eval", "math_donor"):
    ev = json.load(open(f"out/{w}.json")); old = [r["ok"] for r in ev]
    for r in ev: r["ok"] = ok_math(r["parent"], r["a"])
    json.dump(ev, open(f"out/{w}.json", "w")); print(w, "regraded", sum(old), "->", sum(r["ok"] for r in ev), "/", len(ev))
model, tok = load(MODEL); m = model.layers[10].mlp; x = mx.random.normal((1, 8, 1536)).astype(mx.float16)
idx = mx.arange(m.gate_proj.weight.shape[0]); y = m(x); s = Slim(slice_rows(m.gate_proj, idx), slice_rows(m.up_proj, idx), dense(m.down_proj))(x)
print("all-neuron slice vs original, rel diff", float(mx.linalg.norm((y - s).astype(mx.float32)) / mx.linalg.norm(y.astype(mx.float32))))
B = banks(tok); print({k: (len(v), sum(len(q) - SKIP for q in v)) for k, v in B.items()}); print(repr(tok.decode(B["trivia"][0]))[-150:])
print("preamble len", len(chat(tok, "")), "shared", next(i for i,(a,b) in enumerate(zip(chat(tok,"a"),chat(tok,"zz top"))) if a!=b))
S = scores(model, B); K = S["math"].shape[1]
for f in (.5, .25, .125):
    M = {b: [set(r) for r in mask(S, b, int(K*f))] for b in ("math", "trivia", "general", "random0")}
    j = lambda a, b: np.mean([len(x & y) / len(x) for x, y in zip(M[a], M[b])])
    print(f"keep {f}: share of kept neurons in common  math/trivia {j('math','trivia'):.2f}  math/general {j('math','general'):.2f}  trivia/general {j('trivia','general'):.2f}  math/random {j('math','random0'):.2f}")
