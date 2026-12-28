# attention network over the comparison tokens of nnpos.py (JAX). python3 nntrain.py
import pickle,glob,os,sys,numpy as np,jax,jax.numpy as jnp,optax,collections
HOLD='4b492895f449'      # 창운 final: never trained on
def load(ns):
    T,M,G,Y,I=[],[],[],[],[]
    for n in ns:
        m,t,mk,g,y=pickle.load(open('/tmp/nn/pos/%s.pkl'%n,'rb'))
        if not len(y): continue
        T.append(t);M.append(mk);G.append(g);Y.append(y); a=[(n,k,s is not None,q) for q,(k,s,c) in enumerate(m) for _ in range(c)]; I+=a
    return np.concatenate(T).astype(np.float32),np.concatenate(M).astype(np.float32),np.concatenate(G).astype(np.float32),np.concatenate(Y).astype(np.float32),I
def init(key,F,GF,H=64):
    ks=jax.random.split(key,12); d=lambda k,a,b:(jax.random.normal(k,(a,b))*np.sqrt(2/a),jnp.zeros(b))
    return dict(a=d(ks[0],F+GF,H),b=d(ks[1],H,H),q=d(ks[2],H,4),k=d(ks[3],H,H),v=d(ks[4],H,H),o1=d(ks[5],5*H+GF,H),o2=d(ks[6],H,H),o3=d(ks[7],H,1),sq=d(ks[8],H,H),sk=d(ks[9],H,H),sv=d(ks[10],H,H))
def L(p,x): return x@p[0]+p[1]
def fwd(p,T,M,G,key=None):
    x=jnp.concatenate([T,jnp.repeat(G[:,None],T.shape[1],1)],-1); h=jax.nn.gelu(L(p['a'],x)); h=h+jax.nn.gelu(L(p['b'],h))
    a=jnp.einsum('bid,bjd->bij',L(p['sq'],h),L(p['sk'],h))/8-1e9*(1-M[:,None]); h=h+jnp.einsum('bij,bjd->bid',jax.nn.softmax(a),L(p['sv'],h))   # comparisons look at each other
    w=jax.nn.softmax(L(p['q'],h)-1e9*(1-M[...,None]),1); z=jnp.einsum('bih,bid->bhd',w,L(p['v'],h)).reshape(len(T),-1); mx=jnp.max(h-1e9*(1-M[...,None]),1)
    u=jnp.concatenate([z,mx,G],-1)
    if key is not None: u=u*jax.random.bernoulli(key,.85,u.shape)/.85
    u=jax.nn.gelu(L(p['o1'],u)); u=u+jax.nn.gelu(L(p['o2'],u)); return L(p['o3'],u)[:,0]
def train(D,seed,ep=8,bs=1024):
    T,M,G,Y=D; key=jax.random.PRNGKey(seed); p=init(key,T.shape[2],G.shape[1]); n=len(Y); st=n//bs; opt=optax.adamw(optax.cosine_decay_schedule(2e-3,ep*st),weight_decay=1e-3); s=opt.init(p)
    def loss(p,T,M,G,Y,k): return optax.sigmoid_binary_cross_entropy(fwd(p,T,M,G,k),Y).mean()
    @jax.jit
    def step(p,s,T,M,G,Y,k): l,g=jax.value_and_grad(loss)(p,T,M,G,Y,k); u,s=opt.update(g,s,p); return optax.apply_updates(p,u),s,l
    r=np.random.default_rng(seed)
    for e in range(ep):
        o=r.permutation(n); ls=[]
        for i in range(st): b=o[i*bs:(i+1)*bs]; key,k=jax.random.split(key); p,s,l=step(p,s,T[b],M[b],G[b],Y[b],k); ls.append(l)
        print('  epoch',e,float(np.mean(ls)),flush=True)
    return p
f_=jax.jit(fwd)
def pred(ps,T,M,G,bs=8192): return np.mean([np.concatenate([np.asarray(f_(p,T[i:i+bs],M[i:i+bs],G[i:i+bs])) for i in range(0,len(T),bs)]) for p in ps],0)
def parts(z,y,I):
    "per part version: highest score and whether it holds an error"
    d={}
    for s,v,i in zip(z,y,I):
        k=(i[0],i[3]); a=d.setdefault(k,[-99,0,-99,i[1],i[2]]); a[0]=max(a[0],s); a[1]|=int(v)
        if v: a[2]=max(a[2],s)
    return d
def report(d,ndoc):
    clean=np.array([a[0] for a in d.values() if not a[4]]); bad=np.array([a[2] for a in d.values() if a[1]]); out=[]
    for per in(1,2,5,10,20):   # false marks allowed per drawing
        th=np.sort(clean)[::-1][min(len(clean)-1,int(per*ndoc))]; out.append((per,round(float((bad>th).mean()),3),round(float(th),2)))
    return out
if __name__=='__main__':
    ns=sorted(os.path.basename(f)[:-4] for f in glob.glob('/tmp/nn/pos/*.pkl')); ns=[n for n in ns if n!=HOLD]; r=np.random.default_rng(0); r.shuffle(ns); te=ns[:55]; tr=ns[55:]; print(len(tr),len(te))
    A=load(tr); B=load(te); print(A[0].shape,A[3].mean()); ps=[train(A[:4],s) for s in range(2)]
    z=pred(ps,*B[:3]); d=parts(z,B[3],B[4]); print('held-out drawings: (false marks per drawing, caught, threshold)',report(d,len(te))); 
    zt=pred(ps,*A[:3]); print('training drawings:',report(parts(zt,A[3],A[4]),len(tr)))
    pickle.dump(dict(nets=jax.tree.map(np.asarray,ps),test=te,rep=report(d,len(te))),open('/tmp/full/res/pos_model.pkl','wb'))
