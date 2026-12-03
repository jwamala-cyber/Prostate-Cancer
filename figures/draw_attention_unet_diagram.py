"""Draws Figure 3 (architecture of the Attention U-Net used in the study). Output: figure3_attention_unet.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
plt.rcParams["font.family"]="DejaVu Serif"
fig,ax=plt.subplots(figsize=(13,7.2),dpi=300)
ax.set_xlim(0,130); ax.set_ylim(0,72); ax.axis("off")
C_ENC="#cfe3f5"; C_DEC="#d9f0d3"; C_BR="#fde7c4"; C_AG="#f8d0d0"; C_IO="#eeeeee"
def box(x,y,w,h,txt,c,fs=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=0.8",fc=c,ec="#333333",lw=1))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs)
def arr(x1,y1,x2,y2,c="#333333",ls="-",lw=1.3):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,color=c,lw=lw,linestyle=ls))
W,H=19,7
levels=[(62,"256×256","64"),(47,"128×128","128"),(32,"64×64","256")]
# input
box(1,62,10,H,"Input\nT2W slice\n256×256×1",C_IO,8)
encx=14; decx=93
for i,(y,res,f) in enumerate(levels):
    box(encx,y,W,H,f"Encoder block {i+1}\n2 × [Conv 3×3, ReLU]\n{f} filters, {res}",C_ENC,7.5)
    box(decx,y,W,H,f"Decoder block {i+1}\nConcat + 2 × [Conv\n3×3, ReLU], {f} filters",C_DEC,7.5)
    # attention gate
    ax.add_patch(Circle((70,y+H/2),3.2,fc=C_AG,ec="#333333",lw=1)); ax.text(70,y+H/2,"AG",ha="center",va="center",fontsize=9,weight="bold")
    arr(encx+W+0.3,y+H/2,66.8,y+H/2,"#1f5fa8",ls="--")
    ax.text(50,y+H/2+0.9,"skip features $x$",fontsize=7.5,color="#1f5fa8",ha="center")
    arr(73.2,y+H/2,decx-0.3,y+H/2,"#b03030")
    ax.text(83,y+H/2+0.9,r"gated $\hat{x}$",fontsize=7.5,color="#b03030",ha="center")
    if i<2:
        arr(encx+W/2,y-0.3,encx+W/2,levels[i+1][0]+H+0.3)
        ax.text(encx+W/2+1,y-4,"Max-pool 2×2",fontsize=7.5)
arr(11.3,62+H/2,encx-0.3,62+H/2)
# bridge
box(50,15,W+2,H,"Bridge\n2 × [Conv 3×3, ReLU]\n512 filters, 32×32",C_BR,7.5)
arr(encx+W/2,31.7,encx+W/2,18.5); arr(encx+W/2,18.5,51.7,18.5)
ax.text(encx+W/2+1,25,"Max-pool 2×2",fontsize=7.5)
# upsampling path: bridge -> dec3 (y=32), dec3->dec2, dec2->dec1
arr(71.5,18.5,decx+W/2,18.5); arr(decx+W/2,18.5,decx+W/2,31.7)
ax.text(decx+W/2+1,25,"Up-sample 2×2",fontsize=7.5)
arr(decx+W/2,39.3,decx+W/2,46.7); ax.text(decx+W/2+1,42.5,"Up-sample 2×2",fontsize=7.5)
arr(decx+W/2,54.3,decx+W/2,61.7); ax.text(decx+W/2+1,57.5,"Up-sample 2×2",fontsize=7.5)
# gating signals g from coarser decoder level to AG
for gy_src,ag_y in [(18.5,35.5),(35.5,50.5),(50.5,65.5)]:
    pass
ax.annotate("",xy=(70,32+H/2-3.3),xytext=(70,22.4),arrowprops=dict(arrowstyle="-|>",color="#2e7d32",lw=1.2))
ax.text(71,27,"gating signal $g$",fontsize=7.5,color="#2e7d32")
for ysrc,yag in [(32,47),(47,62)]:
    arr(decx-0.3,ysrc+1.6,72.4,yag+H/2-2.4,"#2e7d32")
ax.text(80,44.2,"$g$",fontsize=8,color="#2e7d32"); ax.text(80,59.2,"$g$",fontsize=8,color="#2e7d32")
# output
box(116.5,62,12.5,H,"Conv 1×1\nsigmoid\nmask 256×256×1",C_IO,7.5)
arr(decx+W+0.3,62+H/2,116.2,62+H/2)
# AG inset
ax.add_patch(FancyBboxPatch((2,1),87,10,boxstyle="round,pad=0.3",fc="white",ec="#999999",lw=0.8,ls="--"))
ax.text(3,9.6,"Attention gate (AG)",fontsize=8.5,weight="bold")
seq=[("$x$: Conv 1×1, BN",3),("$g$: Conv 1×1, BN",3)]
ax.text(3,6.2,"$x$ → Conv 1×1 + BN\n$g$ → Conv 1×1 + BN",fontsize=7.5,va="center")
ax.text(18.5,6.2,"→  add  →  ReLU  →  Conv 1×1 ($\\psi$) + BN  →  sigmoid  →  attention map $\\alpha$  →  $\\hat{x}=\\alpha \\cdot x$",fontsize=7.5,va="center")
ax.text(3,2.4,"BN = batch normalisation; ReLU = rectified linear unit; encoder and bridge convolutions use ReLU without BN, as implemented.",fontsize=7.2,style="italic")
plt.savefig("figure3_attention_unet.png",bbox_inches="tight",facecolor="white",dpi=300)
