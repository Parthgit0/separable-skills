"""Statistics for the report, computed only from out/. Writes report/stats.json."""
import json, itertools, numpy as np
from math import comb, sqrt
J=lambda p: json.load(open(p)); S=("logic1w","sums","gsm","trivia"); R={}
def wil(k,n,z=1.96): p=k/n; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/d; return [round(100*max(0,c-h),1),round(100*min(1,c+h),1)]
def mc(a,b): x=sum(p and not q for p,q in zip(a,b)); y=sum(q and not p for p,q in zip(a,b)); n=x+y; return x,y,(min(1,2*sum(comb(n,i) for i in range(min(x,y)+1))/2**n) if n else 1.0)
L=lambda a:J(f"out/moe_{a}.json"); v=lambda a,s:[x["ok"] for x in L(a) if x["suite"]==s]
R["wilson"]={f"{a}|{s}":[sum(v(a,s)),len(v(a,s)),*wil(sum(v(a,s)),len(v(a,s)))] for a in ("math_0.3","mathB_0.3","logicB_0.3","triviaB_0.3","math_0.2","math_0.1","math_0.05","math+logic_0.3","math+logic_0.2") for s in S}
T=[]
for tgt,s in (("mathB","gsm"),("mathB","sums"),("logicB","logic1w"),("triviaB","trivia")):
    for o in ("mathB","logicB","triviaB","generalB","random0","random1","random2"):
        if o!=tgt: T.append([tgt,o,s,*mc(v(tgt+"_0.3",s),v(o+"_0.3",s))])
o=sorted(range(len(T)),key=lambda i:T[i][5]); run=0
for r,i in enumerate(o): run=max(run,min(1,T[i][5]*(len(T)-r))); T[i].append(run)
R["holm30"]=T; print("max Holm p over",len(T),"tests:",max(t[6] for t in T))
Q=lambda a:J(f"out/retest_{a}_0.9.json"); q=lambda a,s:[x["ok"] for x in Q(a) if x["suite"]==s]
R["qwen_retest"]=[[a,b,s,*mc(q(a,s),q(b,s))] for s in("gsm","logic1w") for a in("mathB","mathC","logicB","logicC") for b in("generalB","generalC","random2","random3")]
for t in R["qwen_retest"]: print(t[:3],t[3],t[4],round(t[5],4))
A=dict(np.load("out/moe_scores.npz")); B=["math","logic","trivia","general"]
R["expert_corr"]={f"{a}/{b}":round(float(np.mean([np.corrcoef(x,y)[0,1] for x,y in zip(A["use_"+a],A["use_"+b])])),2) for a,b in itertools.combinations(B,2)}
R["half_mass"]={b:round(float(np.mean([(np.cumsum(np.sort(r)[::-1])/r.sum()<.5).sum()+1 for r in A["use_"+b]])),1) for b in B}
for k in (.3,.2): 
    n=int(32768*k); c=np.stack([np.isin(np.arange(32768),np.argpartition(-r.reshape(-1),n)[:n]).reshape(64,512).sum(1) for r in A["math"]]); R[f"kept_per_expert_{k}"]=dict(empty=float((c==0).sum()/40),median=float(np.median(c)),p90=float(np.quantile(c,.9)),max=int(c.max()))
P=J("out/packed_math_0.2.json"); M=J("out/moe_math_0.2.json"); R["packed_gsm_discordant"]=mc([x["ok"] for x in P if x["suite"]=="gsm"],[x["ok"] for x in M if x["suite"]=="gsm"])
R["hit"]={a:{s:sum(x["hit_limit"] for x in L(a) if x["suite"]==s) for s in S} for a in ("math_0.3","mathB_0.3","logic_0.3","logicB_0.3","trivia_0.3","triviaB_0.3","general_0.3","generalB_0.3","random0_0.3","random1_0.3","random2_0.3")}
json.dump(R,open("report/stats.json","w"),indent=1); print({k:R[k] for k in R if k not in("wilson","holm30","qwen_retest","hit")}); print({k:x for k,x in R["wilson"].items() if "gsm" in k})
