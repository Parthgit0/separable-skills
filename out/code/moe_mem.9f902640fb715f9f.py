import sys; sys.argv=["moe.py"]
from moe import *
mx.set_cache_limit(int(2e8)); model, tok = load(carve.MODEL); L = tests()
print("max working set GB", mx.device_info()["max_recommended_working_set_size"]/1e9, "weights", round(mx.get_active_memory()/1e9,2), "longest prompt", max(len(chat(tok,x["q"])) for x in L), flush=True)
import moe
for pb, bs in ((1,4),(2,6),(2,8),(4,12)):
    moe.PB, moe.BS = pb, bs; mx.reset_peak_memory(); t=time.time()
    X=[x for x in L if x["suite"]=="gsm"][:12]
    try: o=gen8(model,tok,[x["q"] for x in X],120); print(pb,bs,f"peak {mx.get_peak_memory()/1e9:.2f}GB {time.time()-t:.0f}s, {sum(len(tok.encode(z)) for z in o)/(time.time()-t):.0f} tok/s",flush=True)
    except RuntimeError as e: print(pb,bs,"FAILED",str(e)[:80]); break
