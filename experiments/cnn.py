import os,sys,time,json
os.environ.setdefault('XLA_FLAGS','--xla_cpu_multi_thread_eigen=true')
import numpy as np, jax, jax.numpy as jnp, optax
from lib import covers, embed
from sklearn.metrics import roc_auc_score
# fixed high-pass front end: difference filters of order 1..4 (kernel length 5)
HP=np.array([[0,0,1,-1,0],[0,1,-2,1,0],[0,-1,3,-3,1],[1,-4,6,-4,1]],np.float32)
T=8.0   # truncation threshold for residuals
CH=(16,32,64,128)
def init(key):
    p=[];cin=len(HP)
    for c in CH:
        key,k1,k2=jax.random.split(key,3)
        p.append(dict(w=jax.random.normal(k1,(5,cin,c))*np.sqrt(2/(5*cin)),b=jnp.zeros(c),g=jnp.ones(c)))
        cin=c
    key,k=jax.random.split(key); p.append(dict(w=jax.random.normal(k,(cin,1))*0.01,b=jnp.zeros(1))); return p
def conv(x,w): return jax.lax.conv_general_dilated(x,w,(1,),'SAME',dimension_numbers=('NWC','WIO','NWC'))
def fwd(p,x,bn=None):  # x: (B,L) int-valued floats; bn=None: batch stats (train), else stored running stats
    r=conv(x[...,None],jnp.asarray(HP.T[:,None,:].transpose(0,1,2)))
    r=jnp.clip(r,-T,T)/T
    st=[]
    for i,l in enumerate(p[:-1]):
        r=conv(r,l['w'])+l['b']
        if bn is None: m=r.mean((0,1),keepdims=True); v=r.var((0,1),keepdims=True); st.append((m,v))
        else: m,v=bn[i]
        r=(r-m)/jnp.sqrt(v+1e-5)*l['g']
        r=jnp.abs(r) if i==0 else jax.nn.relu(r)
        B,L,C=r.shape; r=r[:,:L//4*4].reshape(B,L//4,4,C).mean(2)
    z=(r.mean(1)@p[-1]['w']+p[-1]['b'])[:,0]
    return (z,st) if bn is None else z
def loss(p,x,y): z,st=fwd(p,x); return optax.sigmoid_binary_cross_entropy(z,y).mean(),st
def train_eval(C,S,G,split=0,epochs=30,crop=16384,bs=16,lr=1e-3,log=None):
    rng=np.random.default_rng(split); u=np.unique(G); g=rng.permutation(u); tr=np.isin(G,g[:len(u)//2]); te=~tr
    Ct,St=C[tr].astype(np.float32),S[tr].astype(np.float32); n=len(Ct); L=C.shape[1]
    p=init(jax.random.PRNGKey(split)); steps=epochs*(n//(bs//2))
    opt=optax.adamw(optax.cosine_decay_schedule(lr,steps),weight_decay=1e-4); st=opt.init(p)
    @jax.jit
    def step(p,st,x,y):
        (l,bs_),gr=jax.value_and_grad(loss,has_aux=True)(p,x,y); up,st=opt.update(gr,st,p); return optax.apply_updates(p,up),st,l,bs_
    pf=jax.jit(fwd); t=time.time(); bn=None
    for ep in range(epochs):
        o=rng.permutation(n); ls=[]
        for b in range(n//(bs//2)):
            i=o[b*(bs//2):(b+1)*(bs//2)]; s=rng.integers(0,L-crop+1,len(i))
            xc=np.stack([Ct[j,a:a+crop] for j,a in zip(i,s)]); xs=np.stack([St[j,a:a+crop] for j,a in zip(i,s)])  # pair constraint, same crop
            fl=rng.random(len(i))<.5; xc[fl]*=-1; xs[fl]*=-1     # polarity flip augmentation
            x=np.r_[xc,xs]; y=np.r_[np.zeros(len(i)),np.ones(len(i))].astype(np.float32)
            p,st,l,b_=step(p,st,jnp.asarray(x),jnp.asarray(y)); ls.append(float(l))
            bn=b_ if bn is None else jax.tree_util.tree_map(lambda a,b:.95*a+.05*b,bn,b_)
        if log: print(f'  ep{ep} loss {np.mean(ls):.4f} {int(time.time()-t)}s',file=log,flush=True)
    Xe=np.r_[C[te],S[te]].astype(np.float32); ye=np.r_[np.zeros(te.sum()),np.ones(te.sum())]
    sc=np.concatenate([np.asarray(pf(p,jnp.asarray(Xe[k:k+64]),bn)) for k in range(0,len(Xe),64)])
    auc=roc_auc_score(ye,sc); o=np.argsort(sc); yy=ye[o]; fn=np.r_[0,np.cumsum(yy==1)]/(ye==1).sum(); fa=1-np.r_[0,np.cumsum(yy==0)]/(ye==0).sum()
    return auc,float((.5*(fn+fa)).min())
if __name__=='__main__':
    c,g,sch,pay=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); splits=int(sys.argv[5]) if len(sys.argv)>5 else 1; k0=int(os.environ.get('K0',0))
    ep=int(os.environ.get('EP',30))
    X,G,N=covers(c); X=X if g==0 else np.rint(X*10**(g/20)).astype(np.int16); n=X.shape[1]; nb=int(pay*n)//2*2
    S=np.array([embed(x,sch,nb,i*31+int(pay*100),4) for i,x in enumerate(X)])
    R=[]
    for k in range(k0,k0+splits):
        a,e=train_eval(X,S,G,k,epochs=ep,log=sys.stdout); R.append((a,e)); print(c,g,sch,pay,'split',k,'auc %.3f pe %.3f'%(a,e),flush=True)
    os.makedirs('cnnr',exist_ok=True)
    for k,(a,e) in zip(range(k0,k0+splits),R): json.dump(dict(c=c,g=g,s=sch,p=pay,ep=ep,k=k,auc=a,pe=e),open(f'cnnr/{c}_{g}_{sch}_{pay}_k{k}.json','w'))
