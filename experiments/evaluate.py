import os; os.environ['OPENBLAS_NUM_THREADS']='1'
import glob,re,json; from clf import *; from multiprocessing import Pool
def one(f):
    c,g,s,p,W=os.path.basename(f)[:-4].split('_'); G=np.load(f'f/{c}_meta.npz')['G']; C=np.load(f'f/{c}_{g}_-1_0_4.npz'); Z=np.load(f)
    J=lambda q:prep(np.hstack([q['B'],q['A']])); r=dict(c=c,g=int(g),s=int(s),p=float(p),W=int(W))
    for k,C1,Z1 in (('gen',prep(C['B']),prep(Z['B'])),('all',J(C),J(Z))):
        a,e,R=run(C1,Z1,G,10,ret=True); r[k+'_auc']=a.tolist(); r[k+'_pe']=e.tolist()
    y=np.r_[np.zeros(len(G)),np.ones(len(G))]
    for j,k in enumerate(('spa','rs')): q=np.r_[C['S'][:,j],Z['S'][:,j]]; r[k]=float(roc_auc_score(y,np.nan_to_num(q)))
    Q=Z['Q']; r['snr']=[float(np.mean(Q[:,0])),float(np.std(Q[:,0]))]; r['psnr']=[float(np.mean(Q[:,1])),float(np.std(Q[:,1]))]; r['chg']=float(Q[:,2].mean()); return r
if __name__=='__main__':
    F=[f for f in glob.glob('f/*.npz') if 'meta' not in f and '_-1_0_' not in f]
    with Pool(2) as p: R=p.map(one,F,chunksize=1)
    json.dump(R,open('res.json','w')); print(len(R))
