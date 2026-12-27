import ctypes,numpy as np,wave,glob,os
L=ctypes.CDLL(os.path.dirname(os.path.abspath(__file__))+'/stego.so')
P=lambda a:a.ctypes.data_as(ctypes.c_void_p); L.spa.restype=L.rsa.restype=ctypes.c_double
def rd(f):
    with wave.open(f) as w: assert w.getsampwidth()==2 and w.getnchannels()==1; return np.frombuffer(w.readframes(w.getnframes()),np.int16).copy(),w.getframerate()
def embed(x,sch,nb,seed,W=4):
    y=np.empty_like(x); r=L.embed(P(x),len(x),sch,W,nb,ctypes.c_uint64(seed),P(y)); return y if r>=0 else None
spa=lambda x:L.spa(P(x),len(x)); rsa=lambda x:L.rsa(P(x),len(x))
def feats(x,aware,seed):
    f=np.empty(2*L.featdim(aware)); L.feats(P(x),len(x),aware,ctypes.c_uint64(seed),P(f)); return f
def covers(c):
    R=os.environ.get('HASE_DATA','/home/claude/data'); X=[];G=[];N=[]
    if c=='speech':
        for f in sorted(glob.glob(R+'/sp/*.wav')):
            x,sr=rd(f); n=32000
            if len(x)<n: continue
            o=(len(x)-n)//2; x=x[o:o+n]
            if np.mean(np.diff(x)==0)>.25 or np.abs(x).max()<200: continue
            X.append(x.copy());G.append(os.path.basename(f).split('_')[0]);N.append(os.path.basename(f))
    else:
        for f in sorted(glob.glob(R+'/esc/audio/*.wav')):
            x,sr=rd(f); n=65536
            z=np.diff(x)==0; cs=np.r_[0,np.cumsum(z)]; st=np.arange(0,len(x)-n,4096); fr=[(cs[s+n-1]-cs[s])/n for s in st]; k=int(np.argmin(fr))
            if fr[k]>.25: continue
            x=x[st[k]:st[k]+n]
            if np.abs(x).max()<200: continue
            X.append(x.copy()); G.append(os.path.basename(f).split('-')[1]); N.append(os.path.basename(f))
    return np.array(X),np.array(G),N
