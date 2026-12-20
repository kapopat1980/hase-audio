import numpy as np
def nl(S):
    S=np.array(S);m=0
    par=np.array([bin(i).count('1')&1 for i in range(256)])
    for b in range(1,256):
        f=1-2*par[S&b].astype(int); h=f.copy(); n=1
        while n<256:
            h=h.reshape(-1,2*n); h=np.concatenate([h[:,:n]+h[:,n:],h[:,:n]-h[:,n:]],1).ravel(); n*=2
        m=max(m,np.abs(h).max())
    return 128-m//2
def du(S):
    S=np.array(S);x=np.arange(256); return max(np.bincount(S[x]^S[x^a],minlength=256).max() for a in range(1,256))
