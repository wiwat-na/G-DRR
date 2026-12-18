import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
INK="#1f1f1f"; MUTED="#6b6b6b"; FILL="#eef3fc"; EDGE="#2a6fdb"; EVAL="#f3f3f3"
fig,ax=plt.subplots(figsize=(7.2,3.4)); ax.set_xlim(0,100); ax.set_ylim(0,48); ax.axis("off")
plt.rcParams.update({"font.family":"DejaVu Sans"})
def box(x,y,w,h,t,fc=FILL,ec=EDGE,ls="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=1,ls=ls))
    ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7,color=INK)
def arr(x1,y1,x2,y2):
    ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",color=MUTED,lw=0.9,shrinkA=1,shrinkB=1))
ax.text(1,46,"Training window (labels: PU only)",fontsize=7.5,color=MUTED)
box(1,33,15,8,"Transactions\nand graph")
box(22,37,18,6,"Account features\n(51 stats + SIGN)")
box(22,27,18,6,"PU labels s\n(fraction c, SCAR)")
box(46,37,18,6,"Bagging PU ranker f")
box(46,27,18,6,"PCA-2 → shifted-grid\ndensity → penalty D′")
box(70,27,28,16,"Pre-deployment observables\nn_lab · core enrichment ·\nout-of-fold PU gain\n\nDecision: rule LR or\nconfirmation gate → λ ∈ {0, 0.3, …}")
arr(16,37,22,40); arr(16,37,22,30); arr(40,40,46,40); arr(40,30,46,40); arr(40,40,46,30); arr(64,40,70,38); arr(64,30,70,32); ax.plot([40.4,43,43,67],[28.5,28.5,24.5,24.5],color=MUTED,lw=0.9); arr(67,24.5,70,28)
ax.plot([0,100],[22,22],color="#d0d0d0",lw=0.8,ls="--")
ax.text(1,19,"Test window (later days)",fontsize=7.5,color=MUTED)
box(1,4,22,10,"Score all unlabelled\ncandidates:\nrank(f)/|T| − λ·D′")
box(30,4,22,10,"Alert queue\n(top-K% reviewed)")
box(59,4,39,10,"Evaluation only: true labels\nΔ = AUPRC(re-ranked) − AUPRC(f),\nworst-decile Δ, ΔTP in top K%",fc=EVAL,ec=MUTED,ls="--")
arr(84,27,12,14); arr(23,9,30,9); arr(52,9,59,9)
fig.tight_layout(); fig.savefig("fig_pipeline.pdf"); fig.savefig("fig_pipeline.png",dpi=200)
