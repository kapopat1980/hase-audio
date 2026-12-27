import os,sys,time; R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); sys.path[:0]=[R]
import numpy as np,hase_stc as hs
rng=np.random.default_rng(0)
for x in (rng.normal(0,300,20001).astype(np.int16),rng.integers(-32768,32768,8000).astype(np.int16),np.zeros(6000,np.int16),np.full(6000,32767,np.int16)):
    for f in (0,.5,1):
        m=os.urandom(int(hs.capacity_bytes(len(x))*f)); k=os.urandom(32); y=hs.embed(x,m,k)
        assert hs.extract(y,k)==m and abs(y.astype(int)-x).max()<=1
    try: hs.extract(y,os.urandom(32)); print('BAD')
    except Exception as e: assert type(e).__name__=='InvalidTag'
x=rng.normal(0,300,16000*30).astype(np.int16); m=os.urandom(24000); k=os.urandom(32)
t=time.time(); y=hs.embed(x,m,k); t1=time.time(); assert hs.extract(y,k)==m; t2=time.time()
print('30 s at 16 kHz, 24 kB: embed %.2f s, extract %.2f s, changed %.4f'%(t1-t,t2-t1,np.mean(x!=y)))
print('all HASE-STC round-trip, range and wrong-key checks passed')
