import sys,time
import feat
from feat import *
if __name__=='__main__':
    D={}; GA=(0,-12,-24)
    for c in ('speech','env'):
        X,G,N=covers(c)
        for g in GA: D[c,g]=X if g==0 else np.rint(X*10**(g/20)).astype(np.int16)
    feat.D=D
    J=[(c,g,s,p,4) for s in (44,50) for g in GA for c in ('speech','env') for p in PAY]
    t=time.time()
    with Pool(2) as p:
        for k,a in enumerate(p.imap_unordered(job,J)): print(k,len(J),a,int(time.time()-t),flush=True)
    print('DONE')
