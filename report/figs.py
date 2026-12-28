"""All report figures and tables, generated from out/. Run from the project root."""
import csv, json, collections, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.family":"serif","font.serif":["STIX Two Text","STIXGeneral","Times New Roman"],"mathtext.fontset":"stix","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9c9c9c","axes.labelcolor":"#191919","xtick.color":"#444","ytick.color":"#444","axes.grid":False,"pdf.fonttype":42})
B,O,A,Y,G="#257de0","#f47230","#00b894","#f2a600","#8a8a8a"; seqc=LinearSegmentedColormap.from_list("b",["#f4f8fd","#9cc5f3","#257de0","#0d3f7a"])
T=collections.defaultdict(dict)
for r in csv.DictReader(open("out/summary.csv")): T[(r["experiment"],r["selector"],r["draw"],float(r["keep"]))][r["suite"]]=(int(r["correct"]),int(r["n"]))
g=lambda s,d,k,x,e="exp4_moe":T[(e,s,d,k)][x]; pct=lambda t:100*t[0]/t[1]; save=lambda f,n:(f.savefig(f"report/{n}.pdf",bbox_inches="tight",pad_inches=.03),plt.close(f))
SU=["gsm","sums","logic1w","trivia"]; SN=["GSM8K","Sums","Logic","Trivia"]
def heat(ax,M,rows,cols,fmt,vmax=100,vmin=0):
    ax.imshow(M,cmap=seqc,vmin=vmin,vmax=vmax,aspect="auto"); ax.set_xticks(range(len(cols)),cols); ax.set_yticks(range(len(rows)),rows); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks(np.arange(-.5,len(cols)),minor=True); ax.set_yticks(np.arange(-.5,len(rows)),minor=True); ax.grid(which="minor",color="white",lw=2); ax.tick_params(which="minor",length=0)
    for i in range(len(rows)):
        for j in range(len(cols)): ax.text(j,i,fmt(M[i][j]),ha="center",va="center",color="white" if (M[i][j]-vmin)/(vmax-vmin)>.55 else "#191919")
# 1 main heatmap
rows=[("math","Math"),("logic","Logic"),("trivia","Trivia"),("general","General text")]; M=[[np.mean([pct(g(s,d,.3,x)) for d in "AB"]) for x in SU] for s,_ in rows]+[[np.mean([pct(g("random",d,.3,x)) for d in "012"]) for x in SU]]+[[pct(g("math+logic","A",.3,x)) for x in SU]]
f,ax=plt.subplots(figsize=(4.9,2.7)); heat(ax,np.array(M),[n for _,n in rows]+["Random","Math + logic"],SN,lambda v:f"{v:.0f}%"); ax.set_ylabel("Neurons selected by"); ax.xaxis.tick_top(); save(f,"fig_main")
# 2 limit curve
ks=[.5,.3,.2,.1,.05,0.]; f,ax=plt.subplots(figsize=(5.4,2.8)); off={"gsm":-3,"sums":3,"logic1w":0,"trivia":0}
for x,n,c,m in zip(SU,SN,(B,O,A,Y),"osD^"):
    y=[pct(g("math","A",k,x)) for k in ks]; ax.plot(range(6),y,color=c,lw=2,marker=m,ms=6,mec="white",mew=1,label=n)
ax.axhline(80,color="#9c9c9c",lw=.8,ls=(0,(4,3))); ax.set_xticks(range(6),[f"{100*k:.0f}%" for k in ks]); ax.set_xlim(-.25,5.15); ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1.0),frameon=False); ax.set_ylim(-2,105); ax.set_xlabel("Expert neurons kept (selected by math examples)"); ax.set_ylabel("Answers retained (%)"); save(f,"fig_limit")
# 3 qwen exp1
f,axs=plt.subplots(1,2,figsize=(6.3,2.6),sharey=True)
for ax,x,t in zip(axs,("gsm","trivia"),("GSM8K (64 questions)","Trivia (149 questions)")):
    for s,n,c,m in (("math","Math",B,"o"),("trivia","Trivia",O,"s"),("general","General",A,"D"),("random","Random",G,"^")):
        y=[100]+[np.mean([pct(T[("exp1",s,d,k)][x]) for d in (["0","1"] if s=="random" and k>.75 else ["0"] if s=="random" else ["A"])]) for k in (.9,.8,.7)]; ax.plot(range(4),y,color=c,lw=2,marker=m,ms=6,mec="white",mew=1,label=n)
    ax.set_title(t,fontsize=9.5,loc="left"); ax.set_xticks(range(4),["100%","90%","80%","70%"]); ax.set_xlabel("MLP neurons kept"); ax.set_ylim(-3,105)
axs[0].set_ylabel("Answers retained (%)"); f.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc="upper center",bbox_to_anchor=(.52,1.09),frameon=False,title=None); save(f,"fig_qwen1")
# 4 qwen reworded
f,axs=plt.subplots(1,3,figsize=(6.4,2.2),sharey=True); R=[("math","BC","Math"),("logic","BC","Logic"),("trivia","B","Trivia"),("general","BC","General text"),("random","23","Random")]
for ax,x,t in zip(axs,("gsm","logic1w","trivia"),("GSM8K (56)","Logic, one word (73)","Trivia (58)")):
    for i,(s,ds,n) in enumerate(R):
        v=[pct(T[("exp3_reworded",s,d,.9)][x]) for d in ds]; ax.plot([min(v),max(v)],[i,i],color="#c9c9c9",lw=2,zorder=1); ax.scatter(v,[i]*len(v),s=42,color=B,edgecolor="white",lw=1.2,zorder=2)
    ax.set_yticks(range(5),[r[2] for r in R]); ax.set_xlim(0,100); ax.set_title(t,fontsize=9.5,loc="left"); ax.grid(axis="x",color="#e8e8e8",lw=.7); ax.set_axisbelow(True); ax.tick_params(axis="y",length=0)
axs[0].invert_yaxis(); axs[0].set_ylabel("Neurons selected by"); axs[1].set_xlabel("Answers retained (%)"); f.tight_layout(w_pad=1); save(f,"fig_qwen3")
# 5 similarity
st=json.load(open("report/stats.json")); mo=json.load(open("out/mask_agreement.json")); N=["math","logic","trivia","general"]; lab=["Math","Logic","Trivia","General"]
def sym(d,diag): return np.array([[diag[a] if a==b else d.get(f"{a}/{b}",d.get(f"{b}/{a}")) for b in N] for a in N],float)
f,axs=plt.subplots(1,2,figsize=(6.3,2.5)); C=sym(st["expert_corr"],dict.fromkeys(N,1.0)); K=sym(mo["cross_skill_0.3"],mo["same_skill_0.3"])
heat(axs[0],C,lab,lab,lambda v:f"{v:.2f}",1); axs[0].set_title("(a) Expert-usage correlation",fontsize=9.5,loc="left"); heat(axs[1],K,lab,lab,lambda v:f"{v:.2f}",1); axs[1].set_title("(b) Shared kept neurons at 30%",fontsize=9.5,loc="left"); f.tight_layout(w_pad=2); save(f,"fig_sim")
# 6 kept per expert
S=dict(np.load("out/moe_scores.npz"))["math"]; n=int(32768*.2); c=np.stack([np.sort(np.isin(np.arange(32768),np.argpartition(-r.reshape(-1),n)[:n]).reshape(64,512).sum(1))[::-1] for r in S])
f,ax=plt.subplots(figsize=(5.4,2.7)); im=ax.imshow(c,cmap=seqc,aspect="auto",vmin=0,vmax=512,extent=(.5,64.5,39.5,-.5)); ax.set_xlabel("Experts in each layer, sorted by neurons kept"); ax.set_ylabel("Layer"); cb=f.colorbar(im,ax=ax,pad=.02); cb.set_label("Neurons kept (of 512)"); cb.outline.set_visible(False); save(f,"fig_kept")
# tables
nm={"math":"Math","logic":"Logic","trivia":"Trivia","general":"General","random":"Random","math+logic":"Math + logic","order":"Ordering only","chain":"Rule chains only","uncut":"Unpruned"}; od=list(nm)
def table(exp,suites,path):
    K=sorted((k for k in T if k[0]==exp),key=lambda k:(-k[3],od.index(k[1]) if k[1]!="uncut" else -1,k[2])); out=[]; last=None
    for k in K:
        if exp=="exp1" and k[1]=="math" and k[3]==1.: continue
        if last is not None and last!=k[3]: out.append(r"\midrule")
        name="No expert neurons" if k[3]==0 else nm[k[1]]; dr="--" if k[1]=="uncut" or k[3]==0 else k[2]; last=k[3]
        out.append(" & ".join([f"{100*k[3]:.0f}\\%",name,dr]+[(f"{T[k][s][0]}/{T[k][s][1]}" if s in T[k] else "--") for s in suites])+r" \\")
    open(path,"w").write("\n".join(out)+"\n")
table("exp1",["gsm","trivia"],"report/t_exp1.tex"); table("exp2_logic",["logic_direct","logic_steps","arith_direct"],"report/t_exp2.tex"); table("exp3_reworded",["logic1w","steps","sums","gsm","trivia"],"report/t_exp3.tex"); table("exp4_moe",["logic1w","sums","gsm","trivia"],"report/t_exp4.tex")
fm=lambda p:("1.00" if p>.995 else f"{p:.3f}" if p>=.001 else "$%s\\times10^{%d}$"%(f"{p:.1e}".split("e")[0],int(f"{p:.1e}".split("e")[1])))
ln={"mathB":"Math","logicB":"Logic","triviaB":"Trivia","generalB":"General","random0":"Random 0","random1":"Random 1","random2":"Random 2"}; sn=dict(gsm="GSM8K",sums="Sums",logic1w="Logic",trivia="Trivia"); o=[];l=None
for a,b,s,x,y,p,h in st["holm30"]:
    if l and l!=(a,s): o.append(r"\midrule")
    o.append(f"{ln[a] if l!=(a,s) else ''} & {sn[s] if l!=(a,s) else ''} & {ln[b]} & {x} & {y} & {fm(p)} & {fm(h)} \\\\"); l=(a,s)
open("report/t_holm.tex","w").write("\n".join(o)+"\n")
o=[]
for x,n,k in (("gsm","GSM8K","gsm"),("sums","Sums","sums"),("logic1w","Logic","logic1w"),("trivia","Trivia","trivia")): o.append(n+" & "+" & ".join(f"{(w:=st['wilson'][f'{a}|{k}'])[0]}/{w[1]} [{w[2]:.0f}, {w[3]:.0f}]" for a in ("math_0.3","math_0.2","math_0.1","math_0.05","math+logic_0.3"))+r" \\")
open("report/t_ci.tex","w").write("\n".join(o)+"\n")
