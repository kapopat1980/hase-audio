import os,sys,json

import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9,8,7.5)):
    plt.rcParams.update({'font.size':sizes[0],'axes.labelsize':sizes[0],'axes.titlesize':sizes[0],'axes.titlelocation':'left','legend.fontsize':sizes[1],'xtick.labelsize':sizes[2],'ytick.labelsize':sizes[2],'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':400,'savefig.bbox':'tight'})
def panel_letter(ax,l,dx=-.18,dy=1.02): ax.text(dx,dy,l,transform=ax.transAxes,weight='bold',fontsize=10)
def check_figure(*a,**k): pass
sys.path.insert(0,os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'),'experiments')); sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from lib import *; import hase
os.makedirs('fig',exist_ok=True)
# ---------- Fig 1
apply_figure_style(sizes=(9,8,7.5))
fig,ax=plt.subplots(figsize=(7.0,3.5)); ax.set_xlim(0,100); ax.set_ylim(0,50); ax.axis('off')
def box(x,y,w,h,t,fc): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.1,rounding_size=1',fc=fc,ec='#444',lw=.8)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.5)
def arr(a,b): ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',lw=.9,color='#333',shrinkA=0,shrinkB=0))
B,G,Y='#dbe8f5','#e0efe0','#fbeed2'
ax.text(0,48.2,'Sender',fontsize=9,weight='bold'); ax.text(0,20.2,'Receiver',fontsize=9,weight='bold')
box(1,38,17,7,'Message $M$',G); box(26,38,27,7,'AES-256-GCM\nencryption',B); box(26,25.5,27,8,'HKDF-SHA256\nmaster key $K$, salt $S$',B); box(61,38,17,7,'±1 LSB\nmatching',Y); box(84,38,15,7,'Stego WAV\n$y$',G)
box(1,25.5,17,8,'Cover WAV $x$\n(even samples)',G); box(61,25.5,17,8,'Keyed weighted\nselection',Y)
arr((18.3,41.5),(25.7,41.5)); arr((39.5,33.8),(39.5,37.7)); arr((53.3,41.5),(60.7,41.5)); arr((53.3,29.5),(60.7,29.5)); arr((69.5,33.8),(69.5,37.7)); arr((78.3,41.5),(83.7,41.5))
ax.plot([9.5,9.5,69.5],[25.2,23,23],color='#333',lw=.9); arr((69.5,23),(69.5,25.2)); ax.text(39.5,19.2,'local activity $a_j$',fontsize=7.5,va='bottom',ha='center')
box(1,6,17,8,'Stego WAV $y$\n(even samples\nunchanged)',G); box(26,6,22,8,'Same activity,\nsame selection',Y); box(55,6,19,8,'Read LSBs',Y); box(81,6,18,8,'AES-256-GCM\ntag check, $M$',B)
arr((18.3,10),(25.7,10)); arr((48.3,10),(54.7,10)); arr((74.3,10),(80.7,10))
fig.savefig('fig/fig1.png'); check_figure(fig,'fig/fig1.png',final_width_in=7.0,min_pt=7,pictures=False); plt.close(fig)
# ---------- Fig 2
X,Gp,N=covers('speech'); i=N.index('p234_003.wav') if 'p234_003.wav' in N else 5; print(N[i])
x=np.rint(X[i]*10**(-12/20)).astype(np.int16); n=len(x); nb=int(.2*n); sr=16000
yh=embed(x,14,nb,3); yl=embed(x,2,nb,3); a=hase.activity(x); w=(a+1.)**4
lo,hi=0,1e30
for _ in range(300):
    m=(lo*hi)**.5 if lo>0 else hi/2
    if lo==0: lo=1e-40
    m=(lo*hi)**.5
    if np.minimum(1,m*w).sum()<nb: lo=m
    else: hi=m
pi=np.minimum(1,lo*w)
apply_figure_style(sizes=(9,8,7.5)); fig,A=plt.subplots(4,1,figsize=(7,5.2),sharex=True,gridspec_kw=dict(hspace=.28,height_ratios=[1.2,1,1,1]))
t=np.arange(n)/sr; A[0].plot(t,x,lw=.4,color='#555'); A[0].set_ylabel('Sample\nvalue'); 
A[1].semilogy(t[1::2],a/16+.05,lw=.4,color='#0072B2'); A[1].set_ylabel('Activity\n$a_j/2W^{\\prime}$' if 0 else 'Mean local\nactivity')
A[2].plot(t[1::2],pi,lw=.4,color='#D55E00'); A[2].set_ylabel('Use\nprobability'); A[2].set_ylim(-.05,1.08)
bw=400; c=lambda y:(np.abs(y.astype(int)-x)!=0).reshape(-1,bw).mean(1); tb=(np.arange(n//bw)+.5)*bw/sr
A[3].step(tb,c(yl),where='mid',color='#777',ls='--',lw=1.2,label='LSB matching'); A[3].step(tb,c(yh),where='mid',color='#D55E00',lw=1.4,label='HASE'); A[3].set_ylabel('Changed\nshare'); A[3].set_xlabel('Time (s)'); A[3].set_ylim(-.01,.4); A[3].legend(ncol=2,loc='upper right')
for q,l in zip(A,'abcd'): panel_letter(q,l,dx=-.12,dy=.98)
fig.align_ylabels(); fig.savefig('fig/fig2.png'); check_figure(fig,'fig/fig2.png',final_width_in=7.0,min_pt=7,pictures=False); plt.close(fig)
# ---------- Fig 3
R=json.load(open('res.json')); val=lambda c,g,s,p,W=4,k='all_auc':next(np.array(r[k]) for r in R if (r['c'],r['g'],r['s'],r['p'],r['W'])==(c,g,s,p,W))
S=[(1,'Keyed LSB replacement','#8C8C8C','s',':'),(2,'Keyed LSB matching','#0072B2','^','--'),(3,'LSB matching revisited','#56B4E9','v','-.'),(4,'Frame-entropy 2-LSB','#B58900','D',(0,(1,1))),(14,'HASE (proposed)','#D55E00','o','-')]
P_=(.05,.1,.2,.3); apply_figure_style(sizes=(9,8,7.5)); fig,A=plt.subplots(2,3,figsize=(7,4.5),sharex=True,sharey=True,gridspec_kw=dict(wspace=.06,hspace=.12))
for r,(c,cn) in enumerate((('speech','Speech'),('env','Environmental'))):
    for q,g in enumerate((0,-12,-24)):
        ax=A[r,q]; ax.axhline(.5,color='#999',lw=.7)
        for s,l,co,mk,ls in S:
            V=[val(c,g,s,p) for p in P_]; ax.errorbar(P_,[v.mean() for v in V],[v.std(ddof=1) for v in V],color=co,marker=mk,ls=ls,ms=4.2 if s!=14 else 5,lw=1.1 if s!=14 else 2,elinewidth=.7,label=l,zorder=3 if s!=14 else 5)
        if r==0: ax.set_title(['Native level','Attenuated by 12 dB','Attenuated by 24 dB'][q])
        if q==0: ax.set_ylabel(cn+'\nDetector AUC')
        if r==1 and q==1: ax.set_xlabel('Payload (bits per sample)')
        ax.set_ylim(.44,1.03); ax.set_xlim(.03,.32); ax.set_xticks([.05,.1,.2,.3])
h,l=A[0,0].get_legend_handles_labels(); fig.legend(h,l,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.085)); 
fig.savefig('fig/fig3.png'); check_figure(fig,'fig/fig3.png',final_width_in=7.0,min_pt=7,pictures=False); plt.close(fig)
# ---------- Fig 4
fig,A=plt.subplots(1,2,figsize=(7,2.6),sharey=True,gridspec_kw=dict(wspace=.08)); E=[0,1,2,4,8]
for q,(c,cn) in enumerate((('speech','Speech'),('env','Environmental'))):
    for g,co,mk,ls in ((-12,'#0072B2','^','--'),(-24,'#D55E00','o','-')):
        V=[val(c,g,10+e,.2) for e in E]; A[q].errorbar(range(5),[v.mean() for v in V],[v.std(ddof=1) for v in V],color=co,marker=mk,ls=ls,ms=4.5,lw=1.4,elinewidth=.7,label=f'Attenuated by {-g} dB')
    A[q].axhline(.5,color='#999',lw=.7); A[q].set_xticks(range(5),E); A[q].set_xlabel('Weight exponent $p$'); A[q].set_title(cn); A[q].set_ylim(.44,1.04); panel_letter(A[q],'ab'[q],dx=-.1)
A[0].set_ylabel('Detector AUC'); A[0].legend(loc='upper right'); fig.savefig('fig/fig4.png'); check_figure(fig,'fig/fig4.png',final_width_in=7.0,min_pt=7,pictures=False)
