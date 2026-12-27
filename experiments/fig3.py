import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from tables import feat,CNN,r
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'savefig.dpi':400,'savefig.bbox':'tight','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
S=[(2,'LSBM'),(14,'HASE'),(50,'STC-D'),(44,'HASE-STC')]
C=['#7a7a7a','#d08c2f','#4f7fb5','#7b4fa0']
fig,A=plt.subplots(1,4,figsize=(7.0,2.5),sharey=True)
for ax,(c,g) in zip(A,[('speech',-12),('speech',-24),('env',-12),('env',-24)]):
    for i,(s,n) in enumerate(S):
        f=feat(c,g,s,.2); a=CNN.get((c,g,s),[])
        ax.bar(i-.19,f,.36,color=C[i],alpha=.35,edgecolor=C[i],lw=.8)
        ax.bar(i+.19,np.mean(a),.36,color=C[i],edgecolor=C[i],lw=.8,yerr=np.std(a,ddof=1) if len(a)>1 else None,capsize=2,error_kw=dict(lw=.7))
    ax.axhline(.5,color='#999',lw=.6,ls=':'); ax.set_ylim(.45,1.02); ax.set_xticks(range(4)); ax.set_xticklabels([n for _,n in S],rotation=35,ha='right',rotation_mode='anchor',fontsize=7)
    ax.set_title(f"{'Speech' if c=='speech' else 'Environmental'}, {str(g).replace('-','−')} dB",fontsize=8,loc='left')
A[0].set_ylabel('Detection AUC')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc='#888',alpha=.35,ec='#888',label='Strongest feature-based'),Patch(fc='#888',ec='#888',label='Waveform network')],loc='upper center',bbox_to_anchor=(.5,1.1),ncol=2,frameon=False,fontsize=7.5)
fig.subplots_adjust(wspace=.08); fig.savefig('fig3.png')
