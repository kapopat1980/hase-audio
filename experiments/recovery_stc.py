"""Exact recovery of the complete HASE-STC implementation on every recording (0.2 bits per sample and full capacity)."""
import os,sys,json,time; R=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.join(R,'..'),R]
import numpy as np, hase_stc as hs; from lib import covers
out={}
for c in ('speech','env'):
    X,G,N=covers(c); ok02=okmax=0; rng=np.random.default_rng(1)
    for x in X:
        k=os.urandom(32); n=len(x)
        m=os.urandom(max(0,int(.2*n)//8-36)); ok02+=hs.extract(hs.embed(x,m,k),k)==m
        m=os.urandom(hs.capacity_bytes(n)); okmax+=hs.extract(hs.embed(x,m,k),k)==m
    out[c]=dict(N=len(X),ok02=int(ok02),okmax=int(okmax)); print(c,out[c],flush=True)
x=np.random.default_rng(0).normal(0,1000,480000).astype(np.int16); k=os.urandom(32); m=os.urandom(12000-36)
te=[];tx=[]
for _ in range(10):
    t=time.perf_counter(); y=hs.embed(x,m,k); te.append(time.perf_counter()-t); t=time.perf_counter(); hs.extract(y,k); tx.append(time.perf_counter()-t)
out['speed']=dict(embed_ms=1000*float(np.median(te)),extract_ms=1000*float(np.median(tx))); print(out['speed'])
json.dump(out,open(os.path.join(R,'..','results','recovery_stc.json'),'w'))
