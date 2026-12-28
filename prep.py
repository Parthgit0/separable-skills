"""Parent baselines. usage: prep.py math_eval|triv_eval|math_donor|math24"""
from carve import *
model, tok = load(MODEL)
for w in sys.argv[1:]:
    t = time.time()
    ev = {"math_eval": lambda: gsm("test")[:96], "math_donor": lambda: gsm("train")[:48], "triv_eval": lambda: popqa()[1][:400],
          "math24": lambda: [dict(q=x["prompt"], a=x["answer"]) for x in json.load(open("data/math24.json"))]}[w]()
    o = gen(model, tok, [r["q"] for r in ev], 20) if w == "triv_eval" else gen(model, tok, [r["q"] for r in ev], 700 if w == "math24" else 320)
    for r, x in zip(ev, o): r["parent"] = x; r["ok"] = (ok_triv if w == "triv_eval" else ok_math)(x, r["a"])
    json.dump(ev, open(f"out/{w}.json", "w"))
    print(f"{w}: parent {sum(r['ok'] for r in ev)}/{len(ev)}  {time.time()-t:.0f}s peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
    for r in [r for r in ev if not r["ok"]][:4]: print("  miss:", repr(r["parent"][-90:]), "| gold", r["a"][:2] if isinstance(r["a"], list) else r["a"])
