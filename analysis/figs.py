import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R="results/"; O="figures/"
BLUE,ORANGE,AQUA,YELLOW="#257de0","#f47230","#00b894","#f2a600"
TXT,TXT2,GRID="#1f1f1f","#5c5c5c","#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":TXT2,"axes.labelcolor":TXT,
  "xtick.color":TXT2,"ytick.color":TXT2,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.8})
def save(f,n):
    f.savefig(O+n+".png",dpi=300,bbox_inches="tight"); f.savefig(O+n+".pdf",bbox_inches="tight"); plt.close(f)

# ---- Fig 2: dAUPRC vs c
s=pd.read_csv(R+"summary_v1.csv"); s=s[s.c!="all"].copy(); s["c"]=s.c.astype(float)
M=[("BaggingPU+InvFL-filter","InvFL-hard (ungated)",ORANGE,"s"),("BaggingPU+AFL-softD0.3","SMR-soft0.3 (ungated)",AQUA,"^"),
   ("BaggingPU+AFL-gated","G-DRR (gated)",BLUE,"o")]
C=[0.01,0.05,0.1,1.0]; xl=["1%","5%","10%","100%"]
f,ax=plt.subplots(1,3,figsize=(7.2,2.6))
for a,ds,t in zip(ax,["HI-Small","LI-Small","PaySim"],["HI-Small","LI-Small","PaySim"]):
    a.axhline(0,color=TXT2,lw=0.8)
    for m,lab,col,mk in M:
        y=[s[(s.ds==ds)&(s.model==m)&(s.c==c)].d.iloc[0] for c in C]
        a.plot(range(4),y,color=col,lw=2,marker=mk,ms=6,mec="white",mew=1,label=lab,zorder=3)
    a.set_xticks(range(4)); a.set_xticklabels(xl); a.set_title(t,fontsize=9.5,color=TXT,loc="left")
    a.grid(axis="y",color=GRID,lw=0.6); a.set_xlabel("label fraction c")
ax[0].set_ylabel("ΔAUPRC vs bagging PU")
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.08))
f.tight_layout(rect=(0,0.06,1,1)); save(f,"fig2_dauprc_vs_c")

# ---- Fig 3: gate-open rate
rate={}
for ds,fn in [("HI-Small","p2_grid_HI_v2.csv"),("LI-Small","p2_grid_LI_v2.csv"),("PaySim","p2_grid_PaySim_v2.csv")]:
    d=pd.read_csv(R+fn); g=d[(d.model=="BaggingPU+AFL-gated")&(d["eval"]=="all")]
    rate[ds]=[g[g.c==c].gate.mean() for c in C]
e=pd.read_csv(R+"elliptic_gated.csv"); g=e[e.model=="BaggingPU+AFL-gated"]; rate["Elliptic"]=[g[g.c==c].gate.mean() for c in C]
print(rate)
f,a=plt.subplots(figsize=(3.6,2.6))
for (ds,col,mk) in zip(rate,[BLUE,ORANGE,AQUA,YELLOW],["o","s","^","D"]):
    a.plot(range(4),rate[ds],color=col,lw=2,marker=mk,ms=6,mec="white",mew=1,label=ds,zorder=3)
a.set_xticks(range(4)); a.set_xticklabels(xl); a.set_ylim(-0.04,1.04); a.set_xlabel("label fraction c")
a.set_ylabel("share of runs with gate open"); a.grid(axis="y",color=GRID,lw=0.6)
a.legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(0.5,-0.25),ncol=4,handlelength=1.8,columnspacing=1); f.tight_layout(); save(f,"fig3_gate_open_rate")

# ---- Fig 1: pipeline
f,a=plt.subplots(figsize=(7.4,3.2)); a.set_xlim(0,100); a.set_ylim(0,44); a.axis("off")
def box(x,y,t,fc="#f3f3f3",ec=TXT2,bold=False,w=17.5,h=9):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.25,rounding_size=1.2",fc=fc,ec=ec,lw=0.9))
    a.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=6.9,color=TXT,weight="bold" if bold else "normal")
def arr(x1,y1,x2,y2,cs="arc3"): a.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=TXT2,lw=0.9,shrinkA=1,shrinkB=1,connectionstyle=cs))
NEW="#dbeafc"; X=[0.5,20.5,40.5,60.5,80.5]; W=17.5
box(X[0],32,"Transactions\n(training window)"); box(X[1],32,"Directed graph\nfeatures X⁽²⁾"); box(X[2],32,"PU learner\n(bagging PU)"); box(X[3],32,"Test scores ρ(x)")
box(X[0],18,"Delayed, partial\nPU labels s"); box(X[2],18,"Out-of-fold naive\nscores z (2-fold)"); box(X[3],18,"Gate: choose λ;\nopen if CI > 0",fc=NEW,ec=BLUE,bold=True)
box(X[4],18,"Alert ranking\nρ(x) − λ·D′(x)",fc=NEW,ec=BLUE)
box(X[1],4,"Quantile transform\n+ PCA-2 (no labels)"); box(X[2],4,"SMR-FLOPTICS\ndensity D(x)",fc=NEW,ec=BLUE); box(X[3],4,"Graded core\npenalty D′(x)",fc=NEW,ec=BLUE)
for i in range(3): arr(X[i]+W+0.3,36.5,X[i+1]-0.3,36.5)
arr(X[0]+W+0.3,22.5,X[2]-0.3,22.5); arr(X[0]+W+0.3,25,X[2]-0.3,33,"arc3,rad=0")
arr(X[1]+W/2,31.7,X[1]+W/2,13.3); arr(X[1]+W+0.3,8.5,X[2]-0.3,8.5); arr(X[2]+W+0.3,8.5,X[3]-0.3,8.5)
arr(X[2]+W+0.3,22.5,X[3]-0.3,22.5); arr(X[3]+W/2,13.3,X[3]+W/2,17.7); arr(X[3]+W+0.3,22.5,X[4]-0.3,22.5)
arr(X[3]+W+0.3,36.5,X[4]+W/2,27.3,"arc3,rad=-0.2"); arr(X[3]+W+0.3,8.5,X[4]+W/2,17.7,"arc3,rad=0.2")
a.text(0.5,0.3,"Blue boxes: components introduced in this paper. All transforms are fitted on the training window; test labels are used only for evaluation.",fontsize=6.6,color=TXT2)
save(f,"fig1_pipeline")
