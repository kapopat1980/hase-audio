# extra ablation jobs (run in the slot of the informed step): features + evaluation
import os,json,glob,time
import feat; from feat import *
from evaluate import one
if __name__=='__main__':
    D={}
    for c in ('speech','env'):
        X,G,N=covers(c)
        for g in (-12,-24): D[c,g]=np.rint(X*10**(g/20)).astype(np.int16)
    feat.D=D
    S=(41,42,48,51,52,53,54,55); J=[(c,g,s,.2,4) for s in S for g in (-12,-24) for c in ('speech','env')]
    t=time.time()
    with Pool(2) as p:
        for k,a in enumerate(p.imap_unordered(job,J)): print(k,len(J),a,int(time.time()-t),flush=True)
    F=[f'f/{c}_{g}_{s}_{p}_{W}.npz' for c,g,s,p,W in J]
    with Pool(2) as p: R=p.map(one,F,chunksize=1)
    json.dump(R,open('res_abl.json','w')); print('DONE')
