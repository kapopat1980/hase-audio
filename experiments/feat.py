import sys,time
from lib import *
from multiprocessing import Pool
PAY=(.05,.1,.2,.3)
def job(a):
    c,g,sch,pay,W=a; X=D[c,g]; n=X.shape[1]; nb=int(pay*n)//2*2; B=[];A=[];S=[];Q=[]
    for i,x in enumerate(X):
        y=x if sch<0 else embed(x,sch,nb,i*31+int(pay*100),W)
        seed=10**9+i                        # same calibration stream for a cover and its stego version
        B.append(feats(y,0,seed));A.append(feats(y,1,seed));S.append((spa(y),rsa(y)))
        e=y.astype(float)-x; m=(e**2).mean(); Q.append((10*np.log10((x.astype(float)**2).mean()/m),10*np.log10(32768**2/m),np.mean(e!=0)) if sch>=0 else (0,0,0))
    np.savez(f'f/{c}_{g}_{sch}_{pay}_{W}.npz',B=np.array(B,np.float32),A=np.array(A,np.float32),S=np.array(S),Q=np.array(Q)); return a
if __name__=='__main__':
    os.makedirs('f',exist_ok=True); D={}; GA=(0,-12,-24)
    for c in ('speech','env'):
        X,G,N=covers(c); np.savez(f'f/{c}_meta.npz',G=G,N=np.array(N),rms=np.sqrt((X.astype(float)**2).mean(1)))
        for g in GA: D[c,g]=X if g==0 else np.rint(X*10**(g/20)).astype(np.int16)   # low-level recordings
    J=[]
    for g in GA:
        for c in ('speech','env'):
            J+=[(c,g,-1,0,4)]+[(c,g,s,p,4) for p in PAY for s in (0,1,2,3,4,10,14,20)]
            if g: J+=[(c,g,s,.2,4) for s in (11,12,18)]+[(c,g,14,.2,W) for W in (2,8,16)]
    t=time.time()
    with Pool(2) as p:
        for k,a in enumerate(p.imap_unordered(job,J)): print(k,len(J),a,int(time.time()-t),flush=True)
    print('DONE')
