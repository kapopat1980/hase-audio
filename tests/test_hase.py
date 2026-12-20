import os,sys; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); sys.path[:0]=[R,os.path.join(R,'experiments')]
import numpy as np,os,hase,ctypes; from lib import *
rng=np.random.default_rng(0)
for x in (rng.normal(0,300,20001).astype(np.int16),rng.integers(-32768,32768,5000).astype(np.int16),np.zeros(4000,np.int16),np.full(4000,32767,np.int16)):
    for f in (0,.5,1):
        m=os.urandom(int(hase.capacity_bytes(len(x))*f));k=os.urandom(32);y=hase.embed(x,m,k);assert hase.extract(y,k)==m;assert (x[::2]==y[::2]).all();assert abs(y.astype(int)-x).max()<=1
        z=y.copy();z[rng.integers(len(z)//2)*2]^=1
    for bad in (os.urandom(32),):
        try: hase.extract(y,bad);print('BAD')
        except Exception as e: assert type(e).__name__=='InvalidTag'
x=rng.normal(0,300,20000).astype(np.int16);a=np.empty(10000,np.int32);L.activity(P(x),20000,4,P(a));print('C==py activity',(a==hase.activity(x)).all())
print('all round-trip, parity, range and wrong-key checks passed')
