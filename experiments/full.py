import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')); import hase; from inform import *
def job(a):
    c,g,p=a; X=lv(D[c][0],g);G=D[c][1];n=X.shape[1];nb=int(p*n)//8; B=[];A=[];Z=[];C=[];bad=0
    for i,x in enumerate(X):
        r=np.random.default_rng(i); k=r.bytes(32); m=r.bytes(nb-hase.TAG-hase.HEAD//8); y=np.ascontiguousarray(hase.embed(x,m,k)); bad+=hase.extract(y,k)!=m
        s=10**9+i; B.append(feats(y,0,s));A.append(feats(y,1,s));Z.append(I(y,s));C.append(I(x,s))
    q=np.load(f'f/{c}_{g}_-1_0_4.npz'); J=lambda b,a,i:np.hstack([prep(np.hstack([b,a])),i])
    a0,e0=run(prep(np.hstack([q['B'],q['A']])),prep(np.hstack([np.array(B,np.float32),np.array(A,np.float32)])),G,10)
    a,e=run(J(q['B'],q['A'],np.array(C)),J(np.array(B,np.float32),np.array(A,np.float32),np.array(Z)),G,10)
    return dict(c=c,g=g,p=p,all_auc=a0.tolist(),joint_auc=a.tolist(),joint_pe=e.tolist(),bad=int(bad),n=len(X))
if __name__=='__main__':
    import inform; D={c:covers(c)[:2] for c in ('speech','env')}; R=[]
    with Pool(2) as p:
        for r in p.imap_unordered(job,[(c,g,q) for q in (.1,.2) for g in (0,-12,-24) for c in D]): R.append(r); print(r['c'],r['g'],r['p'],round(np.mean(r['all_auc']),3),round(np.mean(r['joint_auc']),3),'bad',r['bad'],'/',r['n'],flush=True)
    json.dump(R,open('full.json','w'))
