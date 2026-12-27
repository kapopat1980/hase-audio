import re
import json,glob,numpy as np
from scipy.stats import t as T
import os; E=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results')+'/'
R=json.load(open(E+'res.json'))+json.load(open(E+'res_stc.json'))+json.load(open(E+'res_abl.json'))
I=json.load(open(E+'inform.json')); L=json.load(open(E+'reli.json')); FU=json.load(open(E+'full.json')); RS=json.load(open(E+'recovery_stc.json'))
CNN={}
for f in glob.glob(E+'cnnr/*.json'):
    d=json.load(open(f)); CNN.setdefault((d['c'],d['g'],d['s']),[]).append(d['auc'])
def r(c,g,s,p,k='all_auc',W=4): return np.array(next(x[k] for x in R if (x['c'],x['g'],x['s'],x['p'],x['W'])==(c,g,s,p,W)))
def q(c,g,s,p,k='joint_auc'): return np.array(next(x[k] for x in I if (x['c'],x['g'],x['s'],x['p'])==(c,g,s,p)))
def feat(c,g,s,p):  # strongest feature-based or structural detector run on the scheme
    v=[np.mean(r(c,g,s,p)),np.mean(r(c,g,s,p,'gen_auc')),r(c,g,s,p,'spa').item(),r(c,g,s,p,'rs').item()]
    if s in (2,10,14): v+=[np.mean(q(c,g,s,p)),np.mean(q(c,g,s,p,'inf_auc'))]
    return max(v)
def ttest(a,b): d=a-b; J=len(d); s=np.sqrt((1/J+1)*d.var(ddof=1)); return 2*T.sf(abs(d.mean()/s),J-1)
CN={'speech':'Speech','env':'Environmental'}; GN={0:'native',-12:'−12 dB',-24:'−24 dB'}; P=(.05,.1,.2,.3)
def tab(h,rows): return '| '+' | '.join(h)+' |\n|'+'|'.join([':--']+[':-:']*(len(h)-1))+'|\n'+'\n'.join('| '+' | '.join(x)+' |' for x in rows)+'\n'
SC=[(0,'Sequential LSB replacement'),(1,'Keyed LSB replacement'),(2,'Keyed LSB matching'),(3,'LSB matching revisited'),(4,'Frame-entropy 2-LSB'),(10,'Split lattice, no weighting'),(14,'HASE'),(50,'STC, derivative cost [@chen]'),(44,'HASE-STC')]
def steg(c):
    rows=[[n]+[f'{feat(c,g,s,p):.3f}' for g in (-12,-24) for p in P] for s,n in SC]
    M=np.array([[float(v) for v in x[1:]] for x in rows])
    for j in range(8):
        i=M[:,j].argmin(); rows[i][j+1]='**'+rows[i][j+1]+'**'
    return tab(['Scheme']+[f'{g} / {p:g}' for g in ('−12','−24') for p in P],rows),M
TS,MS=steg('speech'); TE,ME=steg('env')
nat=tab(['Scheme','Speech 0.1','Speech 0.2','Speech 0.3','Env. 0.1','Env. 0.2','Env. 0.3'],[[n]+[f'{feat(c,0,s,p):.3f}' for c in ('speech','env') for p in (.1,.2,.3)] for s,n in SC])
# CNN table
CS=[(2,'Keyed LSB matching'),(14,'HASE'),(50,'STC, derivative cost'),(44,'HASE-STC')]
def cv(c,g,s):
    a=CNN.get((c,g,s),[]); 
    if not a: return '–'
    return f'{np.mean(a):.3f}'+(f' ± {np.std(a,ddof=1):.3f}' if len(a)>1 else '')
cnn=tab(['Scheme']+[f'{CN[c][:3] if c=="env" else "Speech"}, {GN[g]}'.replace('Env','Env.') for c in ('speech','env') for g in (0,-12,-24)],[[n]+[cv(c,g,s) for c in ('speech','env') for g in (0,-12,-24)] for s,n in CS])
featcmp=tab(['Scheme']+[f'{"Speech" if c=="speech" else "Env."}, {GN[g]}' for c in ('speech','env') for g in (0,-12,-24)],[[n]+[f'{feat(c,g,s,.2):.3f}' for c in ('speech','env') for g in (0,-12,-24)] for s,n in CS])
# ablation: coding and cost
AB=[('Binary STC, h = 10',[(44,'cost (a+1)^−4 (HASE-STC)'),(41,'cost (a+1)^−1'),(42,'cost (a+1)^−2'),(48,'cost (a+1)^−8'),(50,'derivative cost [@chen]'),(52,'detectability-model allocation')]),
    ('Ideal binary code (simulated)',[(51,'cost (a+1)^−4'),(53,'detectability-model allocation')]),
    ('Ideal ternary code (simulated)',[(55,'cost (a+1)^−4'),(54,'derivative cost [@chen]'),(20,'detectability-model allocation')])]
rows=[]
GS={'Binary STC, h = 10':'Binary STC','Ideal binary code (simulated)':'Ideal binary (sim.)','Ideal ternary code (simulated)':'Ideal ternary (sim.)'}
for grp,L_ in AB:
    for s,n in L_: rows.append([GS[grp]+', '+re.sub(r"\^−(\d)",r"^−\1^",n)]+[f'{np.mean(r(c,g,s,.2)):.3f}' for c in ('speech','env') for g in (-12,-24)]+[f'{100*np.mean([r(c,-24,s,.2,"chg").item() for c in ("speech","env")]):.1f}%'])
abl='| Coding and costs | Speech −12 | Speech −24 | Env. −12 | Env. −24 | Changed at −24 dB |\n|:------------------------------|:---:|:---:|:---:|:---:|:---:|\n'+'\n'.join('| '+' | '.join(x)+' |' for x in rows)+'\n'
# p-values HASE-STC vs derivative STC, features
sigrows=[]
for c in ('speech','env'):
    for g in (-12,-24):
        a,b=r(c,g,44,.2),r(c,g,50,.2); sigrows.append([f'{CN[c]}, {GN[g]}',f'{np.mean(b-a):+.3f}',f'{ttest(b,a):.2f}'])
sig=tab(['Corpus and level','AUC(derivative) − AUC(HASE-STC)','p'],sigrows).replace('| -','| −').replace('+-','−')
pct=lambda a,b:f'{100*a/b:.1f}'
rec=tab(['Corpus','Files','HASE, 0.2','HASE, full','HASE-STC, 0.2','HASE-STC, full','Frame-entropy map, 0.2','Frame-entropy map, full'],[[CN[c],str(L[c]['N']),f"{L[c]['0.2']['ok']}",f"{L[c]['max']['ok']}",f"{RS[c]['ok02']}",f"{RS[c]['okmax']}",f"{L[c]['fe02']} ({pct(L[c]['fe02'],L[c]['N'])}%)",f"{L[c]['femax']} ({pct(L[c]['femax'],L[c]['N'])}%)"] for c in ('speech','env')])
assert all(L[c][k]['ok']==L[c]['N'] for c in ('speech','env') for k in ('0.2','max')) and all(RS[c]['ok02']==RS[c]['okmax']==RS[c]['N'] for c in ('speech','env'))
def chg(c,s): return next(x['chg'] for x in R if (x['c'],x['g'],x['s'],x['p'],x['W'])==(c,0,s,.2,4))
def sn(c,s): return next(x['snr'] for x in R if (x['c'],x['g'],x['s'],x['p'],x['W'])==(c,0,s,.2,4))
qual=tab(['Scheme','Changed, speech','Changed, env.','SNR speech (dB)','SNR env. (dB)'],[[n,f'{100*chg("speech",s):.1f}%',f'{100*chg("env",s):.1f}%']+[f'{sn(c,s)[0]:.1f} ± {sn(c,s)[1]:.1f}' for c in ('speech','env')] for s,n in SC])
full=tab(['Corpus','Payload','Native','−12 dB','−24 dB'],[[CN[c],f'{p:g}']+[f"{max(np.mean(x['joint_auc']),np.mean(x['all_auc'])):.3f}" for g in (0,-12,-24) for x in FU if (x['c'],x['g'],x['p'])==(c,g,p)] for c in ('speech','env') for p in (.1,.2)])
V=dict(TS=TS,TE=TE,nat=nat,cnn=cnn,featcmp=featcmp,abl=abl,sig=sig,rec=rec,qual=qual,full=full)
if __name__=='__main__':
    for k,v in V.items(): print('==',k); print(v)
    print({k:np.round(v,3) for k,v in CNN.items()})
