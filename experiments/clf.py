import numpy as np,sys,json
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
def prep(F): return np.sign(F)*np.sqrt(np.abs(F))
def fld(Xt,yt,lam):
    a,b=Xt[yt==0],Xt[yt==1]; m0,m1=a.mean(0),b.mean(0); S=np.cov(a.T)+np.cov(b.T); S=S+lam*np.trace(S)/len(S)*np.eye(len(S)); return np.linalg.solve(S,m1-m0),(m0+m1)/2
def ens(Xt,yt,Xe,rng,L=51,d=None,lam=1e-3):
    """bagged random-subspace Fisher discriminants (Kodovsky et al.), score = summed signed projection rank"""
    n=len(yt)//2; D=Xt.shape[1]; d=d or min(D,200); s=np.zeros(len(Xe))
    for _ in range(L):
        f=rng.choice(D,d,replace=False); i=rng.integers(0,n,n); i=np.unique(i); k=np.r_[i,i+n]
        w,m=fld(Xt[np.ix_(k,f)],yt[k],lam); p=(Xt[np.ix_(k,f)]-m)@w; s+=((Xe[:,f]-m)@w)/p.std()
    return s
def pe(y,s):
    o=np.argsort(s); y=y[o]; n=(y==0).sum(); m=(y==1).sum(); fn=np.r_[0,np.cumsum(y==1)]/m; fa=1-np.r_[0,np.cumsum(y==0)]/n; return (.5*(fn+fa)).min()
def run(C,S,G,splits=10,seed=0,ret=False):
    """C,S cover/stego features of the same files; split by group"""
    n=len(C); u=np.unique(G); A=[];E=[];R=[]
    for k in range(splits):
        rng=np.random.default_rng(1000*seed+k); g=rng.permutation(u); tr=np.isin(G,g[:len(u)//2]); te=~tr
        Xt=np.r_[C[tr],S[tr]]; mu,sd=Xt.mean(0),Xt.std(0); ok=sd>1e-9; Z=lambda q:(q[:,ok]-mu[ok])/sd[ok]
        yt=np.r_[np.zeros(tr.sum()),np.ones(tr.sum())]; ye=np.r_[np.zeros(te.sum()),np.ones(te.sum())]
        s=ens(Z(Xt),yt,Z(np.r_[C[te],S[te]]),rng); A.append(roc_auc_score(ye,s));E.append(pe(ye,s)); R.append((ye,s))
    return (np.array(A),np.array(E),R) if ret else (np.array(A),np.array(E))
