# network that reads the fit curves of asmpos.py and says where along the part a group belongs; trained on normal drawings (true move = 0), curves rolled at random
import sys,glob,os,pickle,numpy as np,jax,jax.numpy as jnp,optax
from asmeval import SS
NP=16; W=121   # places kept; curve -60..60 mm, step 1
def group(q,z,p):
    r=[]
    for o2,n2,o1,n1,full,pl in q:
        if full>=.8: continue
        o1=o1.astype(np.float32); o2=o2.astype(np.float32); a=(o1-o1.mean())/max(o1.std(),.7); f=o2/max(n2,1); g=np.minimum(np.log1p(o2),4); b=o1/max(n1,1); r.append((max(a.max()/4,0)+f.max()*2,np.stack([a/3,f,g/2,b,np.full(241,np.log1p(n2)/4),np.full(241,np.log1p(z[0])/4)],-1).astype(np.float32),pl))
    r.sort(key=lambda t:-t[0]); n=len(r); X=np.zeros((NP,241,6),np.float32); M=np.zeros(NP,np.float32)
    for i,t in enumerate(r[:NP]): X[i]=t[1]; M[i]=1
    return X,M,np.log1p(n)/4,[t[2] for t in r[:NP]]
def data(ns):
    X,M,N,I=[],[],[],[]
    for n in ns:
        v=pickle.load(open('/tmp/nn/asm/%s.pkl'%n,'rb'))
        if not isinstance(v,list): continue
        for j,(p,g,z,k,q) in enumerate(v):
            a=group(q,z,p)
            if a[1].sum(): X.append(a[0]);M.append(a[1]);N.append(a[2]);I.append((n,j,p,z,k,a[3]))
    return np.stack(X).astype(np.float16),np.stack(M),np.array(N,np.float32),I
def init(key,C=6,H=24):
    k=jax.random.split(key,6); c=lambda k,w,a,b:(jax.random.normal(k,(w,a,b))*np.sqrt(2/(w*a)),jnp.zeros(b)); return [c(k[0],9,C+1,H),c(k[1],9,H,H),c(k[2],5,H,H),c(k[3],1,2*H,H),(jax.random.normal(k[4],(1,H,1))*.05,jnp.zeros(1))]
def cv(p,x): return jax.lax.conv_general_dilated(x,p[0],(1,),'SAME',dimension_numbers=('NWC','WIO','NWC'))+p[1]
def fwd(p,X,M,N):
    B=X.shape[0]; x=jnp.concatenate([X,jnp.broadcast_to(N[:,None,None,None],X.shape[:3]+(1,))],-1).reshape(B*NP,241,-1); h=jax.nn.gelu(cv(p[0],x)); h=h+jax.nn.gelu(cv(p[1],h)); h=h+jax.nn.gelu(cv(p[2],h)); h=h.reshape(B,NP,241,-1); m=M[:,:,None,None]
    mx=jnp.max(jnp.where(m>0,h,-1e9),1); me=(h*m).sum(1)/jnp.maximum(m.sum(1),1); return cv(p[4],jax.nn.gelu(cv(p[3],jnp.concatenate([mx,me],-1))))[...,0]   # (B,241) evidence for every move
T0=np.abs(SS)<=3.
def train(D,seed,ep=12,bs=64):
    X,M,N,_=D; p=init(jax.random.PRNGKey(seed)); st=len(X)//bs; opt=optax.adamw(optax.cosine_decay_schedule(2e-3,ep*st),weight_decay=1e-3); s=opt.init(p)
    def loss(p,X,M,N,sh):
        e=fwd(p,X,M,N); i=jnp.arange(241); y=jnp.asarray(T0); e=e-1e9*0; t=jax.vmap(lambda k:jnp.roll(y,k))(sh); v=jax.vmap(lambda k:(i-k>=0)&(i-k<241))(sh); e=jnp.where(v,e,-1e9); return (jax.nn.logsumexp(e,1)-jax.nn.logsumexp(jnp.where(t,e,-1e9),1)).mean()
    @jax.jit
    def step(p,s,X,M,N,sh): X=jax.vmap(lambda x,k:jnp.roll(x,k,1))(X.astype(jnp.float32),sh); l,g=jax.value_and_grad(loss)(p,X,M,N,sh); u,s=opt.update(g,s,p); return optax.apply_updates(p,u),s,l
    r=np.random.default_rng(seed)
    for e in range(ep):
        o=r.permutation(len(X)); l=[]
        for i in range(st): b=o[i*bs:(i+1)*bs]; p,s,v=step(p,s,X[b],M[b],N[b],r.integers(-70,71,bs)); l.append(float(v))
        if e%3==2: print('  epoch',e,round(np.mean(l),3),flush=True)
    return p
F=jax.jit(fwd)
def pred(P,D): 
    X,M,N,_=D; return np.mean([np.concatenate([np.asarray(F(p,X[i:i+256].astype(np.float32),M[i:i+256],N[i:i+256])) for i in range(0,len(X),256)]) for p in P],0)
def score(e,d=0.):
    "evidence that the group belongs elsewhere: best move outside +-6 mm minus best near its listed place (list moved by d)"
    s=SS+d; n0=np.abs(s)<=4; fr=(np.abs(s)>=7)&(np.abs(s)<=50); j=np.where(fr)[0][e[:,fr].argmax(1)]; return e[:,fr].max(1)-e[:,n0].max(1),s[j]
if __name__=='__main__':
    te=pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']; al=[os.path.basename(f)[:-4] for f in glob.glob('/tmp/nn/asm/*.pkl')]; CH=('2cee1c48f819','4b492895f449'); al=[n for n in al if n not in CH]; r=np.random.default_rng(1); r.shuffle(al)
    cut=max(12,len(al)//4); B=data(al[:cut]); A=data(al[cut:]); print('train drawings',len(al)-cut,'groups',len(A[0]),'| test',cut,len(B[0]),flush=True)
    P=[train(A,s) for s in range(2)]; e=pred(P,B); c,_=score(e); mv=[(score(e,d*g),d*g) for d in(10,12.5,20,25,35) for g in(1,-1)]
    for per in(.5,1,2,5):
        t=np.sort(c)[::-1][int(per*cut)]; print('false marks per drawing',per,'moved groups caught',round(np.mean([(m[0]>t).mean() for m,_ in mv]),3),'with the right move',round(np.mean([((m[0]>t)&(abs(m[1]-d)<=4)).mean() for m,d in mv]),3),'threshold',round(float(t),2))
    for n in CH:
        D=data([n]); e=pred(P,D); c,s=score(e); o=np.argsort(-c); W={(2193.0,280.0),(1125.4,317.8),(2040.0,159.2),(2040.0,184.2),(1265.4,917.8)}; print(n)
        for i,j in enumerate(o):
            p,z,k=D[3][j][2:5]; w=(p['L'],p['W']) in W and z[0]!=4 or (p['W']==280 and z[1]>1500)
            if i<6 or w: print('  ',i+1,'/',len(o),round(float(c[j]),2),'move',s[j],p['L'],p['W'],z,k,'<<<' if w else '')
    pickle.dump(dict(nets=jax.tree.map(np.asarray,P)),open('/tmp/full/res/asm_model.pkl','wb'))
