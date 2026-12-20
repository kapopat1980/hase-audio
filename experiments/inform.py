import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import json; from lib import *; from clf import *; from multiprocessing import Pool
def I(x,s): f=np.empty(2*L.infdim()); L.infeats(P(x),len(x),ctypes.c_uint64(s),P(f)); return f
def lv(X,g): return X if g==0 else np.rint(X*10**(g/20)).astype(np.int16)
def job(a):
    c,g,s,p=a; X=lv(D[c][0],g);G=D[c][1];n=X.shape[1];nb=int(p*n)//2*2
    C=np.array([I(x,10**9+i) for i,x in enumerate(X)]); Z=np.array([I(embed(x,s,nb,i*31+int(p*100)),10**9+i) for i,x in enumerate(X)])
    a1,e1=run(C,Z,G,10)
    q,w=np.load(f'f/{c}_{g}_-1_0_4.npz'),np.load(f'f/{c}_{g}_{s}_{p}_4.npz'); J=lambda q,I_:np.hstack([prep(np.hstack([q['B'],q['A']])),I_]); a2,e2=run(J(q,C),J(w,Z),G,10)
    return dict(c=c,g=g,s=s,p=p,inf_auc=a1.tolist(),inf_pe=e1.tolist(),joint_auc=a2.tolist(),joint_pe=e2.tolist())
if __name__=='__main__':
    D={c:covers(c)[:2] for c in ('speech','env')}; J=[(c,g,s,p) for g in (0,-12,-24) for c in D for p in (.05,.1,.2,.3) for s in (2,10,14)]
    R=[]
    with Pool(2) as p:
        for r in p.imap_unordered(job,J): R.append(r); print(r['c'],r['g'],r['s'],r['p'],round(np.mean(r['inf_auc']),3),round(np.mean(r['joint_auc']),3),flush=True)
    json.dump(R,open('inform.json','w')); print('DONE')
