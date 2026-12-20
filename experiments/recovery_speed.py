"""Recovery of every file with the released implementation; map stability of the frame-entropy design; quality; integrity; speed."""
import sys,json,time,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
import hase; from lib import *; from multiprocessing import Pool
from cryptography.exceptions import InvalidTag
def fsel(x):
    b=np.empty(len(x)//512,np.int32); c=L.frames_sel(P(x),len(x),P(b)); return b[:c].copy()
def f(a):
    c,i=a; x=D[c][i]; n=len(x); rng=np.random.default_rng(i); o={}
    for name,nb in (('0.2',int(.2*n)//8),('max',hase.capacity_bytes(n))):
        k=rng.bytes(32); m=rng.bytes(nb-(hase.TAG if name=='0.2' else 0)); y=hase.embed(x,m,k); ok=hase.extract(y,k)==m
        e=y.astype(float)-x; o[name]=[ok,10*np.log10((x.astype(float)**2).mean()/(e**2).mean()),10*np.log10(32768**2/(e**2).mean())]
        if name=='0.2':
            z=y.copy(); j=rng.integers(n); z[j]^=1
            # only samples used by the map or the payload matter: flip one embedded bit and one random sample
            hd=hase._positions_header(k,hase._weights(y)); z2=y.copy(); z2[2*hd[int(rng.integers(len(hd)))]+1]^=1
            def rej(q,kk):
                try: hase.extract(q,kk); return False
                except InvalidTag: return True
            o['rej']=[rej(z2,k),rej(y,rng.bytes(32))]
    for name,nb in (('0.2',int(.2*n)//2*2),('max',None)):
        s0=fsel(x); nb=nb or len(s0)*1024; y=embed(x,4,nb,i+5); s1=fsel(y); u=-(-nb//1024); o['fe'+name]=bool(len(s1)>=u and (s0[:u]==s1[:u]).all())
    return o
if __name__=='__main__':
    D={c:covers(c)[0] for c in ('speech','env')}; out={}
    for c in D:
        with Pool(2) as p: R=p.map(f,[(c,i) for i in range(len(D[c]))],chunksize=20)
        N=len(R); out[c]=dict(N=N,**{k:dict(ok=sum(r[k][0] for r in R),snr=[float(np.mean([r[k][1] for r in R])),float(np.std([r[k][1] for r in R]))],psnr=[float(np.mean([r[k][2] for r in R])),float(np.std([r[k][2] for r in R]))]) for k in ('0.2','max')},rej_bit=sum(r['rej'][0] for r in R),rej_key=sum(r['rej'][1] for r in R),fe02=sum(r['fe0.2'] for r in R),femax=sum(r['femax'] for r in R)); print(c,out[c],flush=True)
    # speed, single thread
    x=np.concatenate(list(D['speech'][:15]))[:480000]; k=os.urandom(32); m=os.urandom(12000-16); te=[];tx=[]
    for _ in range(30):
        t=time.perf_counter(); y=hase.embed(x,m,k); te.append(time.perf_counter()-t); t=time.perf_counter(); hase.extract(y,k); tx.append(time.perf_counter()-t)
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    A=AESGCM(k); b=os.urandom(1<<20); ta=[]
    for _ in range(200): t=time.perf_counter(); A.encrypt(bytes(12),b,None); ta.append(time.perf_counter()-t)
    out['speed']=dict(embed_ms=[float(np.median(te)*1e3),float(np.percentile(te,25)*1e3),float(np.percentile(te,75)*1e3)],extract_ms=float(np.median(tx)*1e3),gcm_ms_per_MiB=float(np.median(ta)*1e3)); print(out['speed'])
    json.dump(out,open('reli.json','w'))
