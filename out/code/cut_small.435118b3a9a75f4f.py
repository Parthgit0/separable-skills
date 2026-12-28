"""cut.py with batch 16, a capped MLX cache, and memory logging."""
import runpy, sys, threading, time, resource
import mlx.core as mx, carve
mx.set_cache_limit(int(3e8)); g = carve.gen
carve.gen = lambda model, tok, qs, n, bs=16: g(model, tok, qs, n, 16)
def w():
    t0 = time.time()
    while True: print(f"   t={time.time()-t0:.0f}s active {mx.get_active_memory()/1e9:.2f} cache {mx.get_cache_memory()/1e9:.2f} peak {mx.get_peak_memory()/1e9:.2f} GB rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f}", file=sys.stderr, flush=True); time.sleep(15)
threading.Thread(target=w, daemon=True).start()
sys.argv[0] = "cut.py"; runpy.run_path("cut.py", run_name="__main__")
