"""Figures for the second report, drawn from the saved score files."""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.family":"serif","font.serif":["STIX Two Text","STIXGeneral","Times New Roman"],"mathtext.fontset":"stix","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9c9c9c","axes.labelcolor":"#191919","xtick.color":"#444","ytick.color":"#444","pdf.fonttype":42})
B,O,G="#257de0","#f47230","#8a8a8a"
def save(f,n): f.savefig(f"report2/{n}.pdf",bbox_inches="tight"); f.savefig(f"report2/{n}.png",dpi=170,bbox_inches="tight"); plt.close(f)
c=json.load(open("out/halves/scores.json")); b=json.load(open("out/books/scores.json")); ok=lambda d,n: sum(x["ok"] for x in json.load(open(f"out/{d}/{n}.json")))
br=json.load(open("out/books/scores_brief.json"))
# 1 conversation
R=[("Math part, told the fact","math half, told the city","told the author"),("Math part asks facts part","TALK (asks facts half)","TALK"),("Math part asks itself","talk: asks itself","asks itself"),("Math part asks random cut","talk: asks random","asks random"),("Math part alone","math half alone","math half alone"),("Facts part alone","facts half alone","facts half alone"),
   ("One 30% model",'one 30% model, math+facts',"single"),("One 30% model asks itself",None,"single asks itself")]
f,ax=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True)
for a,(t,D,j) in zip(ax,(("Capital city + arithmetic (90 questions)",c,1),("Book author + arithmetic (76 questions)",b,2))):
    for i,r in enumerate(R):
        v=[100*(br["capitals"]["right"]["single asks itself, unbriefed"][k] if r[j] is None else D[s]["right"][r[j]])/D[s]["n"] for k,s in enumerate("AB")]; col=O if i==1 else B
        a.plot(v,[i,i],color="#c9c9c9",lw=2,zorder=1); a.scatter(v[0],i,s=40,color=col,edgecolor="white",lw=1,zorder=3); a.scatter(v[1],i,s=40,color="white",edgecolor=col,lw=1.6,zorder=2)
    a.set_title(t,fontsize=9.5,loc="left"); a.set_xlim(-4,104); a.grid(axis="x",color="#e8e8e8",lw=.7); a.set_axisbelow(True); a.tick_params(axis="y",length=0); a.set_xlabel("Correct (%)")
ax[0].set_yticks(range(len(R)),[r[0] for r in R]); ax[0].invert_yaxis()
h=[plt.Line2D([],[],ls="",marker="o",ms=6,color=G,label="set A"),plt.Line2D([],[],ls="",marker="o",ms=6,mfc="white",mec=G,mew=1.5,label="set B")]; f.legend(handles=h,ncol=2,loc="upper right",bbox_to_anchor=(.98,1.06),frameon=False); f.tight_layout(); save(f,"fig_talk")
# 2 asking first
f,ax=plt.subplots(1,2,figsize=(6.2,2.5),sharey=True)
for a,(t,d) in zip(ax,(("Capital city + arithmetic","halves"),("Book author + arithmetic","books"))):
    for i,(n,V) in enumerate((("Full (100%)",["uncut"]),("49% kept",["union_0.3","unionB_0.3"]),("30% kept",["mix_0.3","mixB_0.3"]))):
        for k,v in enumerate(V):
            y=i+(k-(len(V)-1)/2)*.32; p,q=ok(d,f"{v}__need"),ok(d,f"{v}__talk-{v}-{v}"); a.plot([p,q],[y,y],color="#c9c9c9",lw=2,zorder=1); a.scatter(p,y,s=38,color="white",edgecolor=G,lw=1.6,zorder=2); a.scatter(q,y,s=38,color=B,edgecolor="white",lw=1,zorder=3)
    a.set_title(t,fontsize=9.5,loc="left"); a.set_xlim(40,98); a.grid(axis="x",color="#e8e8e8",lw=.7); a.set_axisbelow(True); a.tick_params(axis="y",length=0); a.set_xlabel("Correct (of 96)")
ax[0].set_yticks(range(3),["Full (100%)","49% kept","30% kept"]); ax[0].set_ylim(2.5,-.5)
h=[plt.Line2D([],[],ls="",marker="o",ms=6,mfc="white",mec=G,mew=1.5,label="answers directly"),plt.Line2D([],[],ls="",marker="o",ms=6,color=B,label="asks itself first")]; f.legend(handles=h,ncol=2,loc="upper right",bbox_to_anchor=(.98,1.08),frameon=False); f.tight_layout(); save(f,"fig_ask")
# 3 router
s=json.load(open("out/router/scores.json"))["models"]; M=[("logic_0.3","Logic A"),("logicB_0.3","Logic B"),("trivia_0.3","Facts A"),("triviaB_0.3","Facts B")]; reach=[(.528,.192),(.524,.188),(.607,.165),(.595,.168)]
f,ax=plt.subplots(1,2,figsize=(6.4,2.5)); y=np.arange(4)
for i,(p,q) in enumerate(reach): ax[0].plot([p,q],[i,i],color="#c9c9c9",lw=2,zorder=1); ax[0].scatter(p,i,s=40,color=G,edgecolor="white",zorder=2); ax[0].scatter(q,i,s=40,color=O,edgecolor="white",zorder=2)
ax[0].set_xlim(0,.7); ax[0].set_xlabel("Router pull toward deleted neurons"); ax[0].set_title("The pull fell...",fontsize=9.5,loc="left")
for k,(n,l,col) in enumerate((("normal","Normal router",G),("fix","Corrected",O),("scram","Scrambled correction","#c3d9f3"))):
    v=[s[m]["loops"][n] for m,_ in M]; ax[1].barh(y+(k-1)*.27,v,.24,color=col,label=l); [ax[1].text(x+.6,yy+(k-1)*.27,f"{x:.0f}",va="center",fontsize=7.5,color="#444") for x,yy in zip(v,y)]
ax[1].set_xlim(0,39); ax[1].set_xlabel("Answers that loop (of 54)"); ax[1].set_title("...but looping did not",fontsize=9.5,loc="left")
for a in ax: a.set_yticks(y,[m[1] for m in M]); a.set_ylim(3.6,-.6); a.tick_params(axis="y",length=0)
h,l=ax[1].get_legend_handles_labels(); f.legend(h,l,ncol=3,loc="upper center",bbox_to_anchor=(.55,1.08),frameon=False); f.tight_layout(); save(f,"fig_router")
