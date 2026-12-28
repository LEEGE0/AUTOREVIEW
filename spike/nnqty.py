# quantity network: predicts the EA of a part from similar parts (any size) in other drawings and from the drawing it is in; the written EA is not an input
import sys,pickle,re,collections,numpy as np; sys.path.insert(0,'/tmp/full')
import jax,jax.numpy as jnp,optax,pnqty,nntrain
from nntrain import L
HOLD='4b492895f449'; OLD='2cee1c48f819'; CL=[1,2,3,4,5,6,8,10]; ci=lambda q:int(np.argmin([abs(q-c) for c in CL])); K=16
D=pickle.load(open('res/docs3.pkl','rb'))
if __name__=='__main__': D[OLD]=pickle.load(open('/tmp/one_2cee1c48f819/res/docs3.pkl','rb'))[OLD]   # test drawing, never trained on
TY=['PKO','PKI','옥외','옥내']
fam=lambda pn:re.sub(r'\d+[A-Z]*$','',re.sub(r'[\s_\-/()]','',pn.upper())[:7]) if pn else ''
R=[]; X=[]
for n in sorted(D):
    sk=pnqty.copies(D[n]['parts']); z=[(i,p) for i,p in enumerate(D[n]['parts']) if i not in sk and p.get('q') and p.get('L') and p['L']<=3500 and not (p.get('pn') or '').startswith('RAL')]
    z.sort(key=lambda a:(round(a[1]['bb'][0]/1500),-a[1]['bb'][1])); m=D[n]['meta']
    for j,(i,p) in enumerate(z):
        hd=collections.Counter(round(h[2]) for h in p['holes']); ty=[float(t in (m.get('typ') or '')) for t in TY]
        R.append(dict(n=n,i=i,p=p,q=p['q'],nb=[z[k][1]['q'] if 0<=k<len(z) else 0 for k in(j-3,j-2,j-1,j+1,j+2,j+3)],faces=min(float(m.get('faces') or 1),12),ty=ty,pn=pnqty.norm(p.get('pn')) or '',fam=fam(p.get('pn'))))
        X.append([np.log(p['L'])*12,np.log(p['W'])*8,p['t']*2.5]+[np.log1p(hd.get(d,0))*1.2 for d in(2,3,5,6,11,13)]+[np.log1p(p['nh']),np.log1p(p.get('nline') or 0)*1.2])
X=np.array(X,np.float32); DN=np.array([r['n'] for r in R]); Q=np.array([ci(r['q']) for r in R]); 
def feats(ix,ban):
    "tokens of the K most alike parts, one per other drawing"
    T=np.zeros((len(ix),K,14+len(CL)),np.float32); M=np.zeros((len(ix),K),np.float32); G=np.zeros((len(ix),8+11+2),np.float32); ok=~np.isin(DN,list(ban))
    FA=np.array([r['faces'] for r in R]); PNs=np.array([r['pn'] for r in R]); FM=np.array([r['fam'] for r in R]); TYa=np.array([r['ty'] for r in R]); NBm=np.array([np.mean([v for v in r['nb'] if v] or [1]) for r in R])
    for a,i in enumerate(ix):
        r=R[i]; d=((X-X[i])**2).sum(1)
        if r['pn']: d=d-6.*(PNs==r['pn'])-2.*(FM==r['fam'])
        d=np.where(ok&(DN!=r['n']),d,1e9); o=np.argpartition(d,150)[:150]; o=o[np.argsort(d[o])]; seen=set(); t=0
        for j in o:
            if DN[j] in seen: continue
            seen.add(DN[j]); T[a,t]=np.r_[(X[j]-X[i])[:3]/3,np.abs(X[j]-X[i])[3:].sum()/3,np.sqrt(max(d[j]+8,0))/4,float(PNs[j]==r['pn'] and r['pn']!=''),float(FM[j]==r['fam'] and r['pn']!=''),(FA[j]-FA[i])/4,np.log(FA[j]/FA[i]),(TYa[j]==TYa[i]).all(),NBm[j]/3,NBm[i]/3,t/K,1,np.eye(len(CL))[Q[j]]]; M[a,t]=1; t+=1
            if t==K: break
        G[a]=np.r_[r['faces']/6,np.log(r['faces']),r['ty'],r['pn']!='',len(ix)/200*0,X[i]/10,NBm[i]/3,0]
    return T,M,G
def fwd(p,T,M,G,key=None):
    x=jnp.concatenate([T,jnp.repeat(G[:,None],K,1)],-1); h=jax.nn.gelu(L(p['a'],x)); h=h+jax.nn.gelu(L(p['b'],h)); s=L(p['q'],h)-1e9*(1-M[...,None]); w=jax.nn.softmax(s,1)
    z=jnp.einsum('bih,bid->bhd',w,L(p['v'],h)).reshape(len(T),-1); u=jnp.concatenate([z,jnp.max(h-1e9*(1-M[...,None]),1),G],-1)
    if key is not None: u=u*jax.random.bernoulli(key,.8,u.shape)/.8
    u=jax.nn.gelu(L(p['o1'],u)); u=u+jax.nn.gelu(L(p['o2'],u)); vote=jnp.einsum('bi,bic->bc',w[...,0],T[...,14:]); return L(p['oc'],u)+jnp.log(vote+.02)
def train(T,M,G,Y,seed,ep=12,bs=512):
    key=jax.random.PRNGKey(seed); p=nntrain.init(key,T.shape[2],G.shape[1]); p['oc']=(jnp.zeros((64,len(CL))),jnp.zeros(len(CL))); n=len(Y); st=n//bs; opt=optax.adamw(optax.cosine_decay_schedule(1e-3,ep*st),weight_decay=3e-3); s=opt.init(p)
    loss=lambda p,T,M,G,Y,k:optax.softmax_cross_entropy_with_integer_labels(fwd(p,T,M,G,k),Y).mean()
    @jax.jit
    def step(p,s,T,M,G,Y,k): l,g=jax.value_and_grad(loss)(p,T,M,G,Y,k); u,s=opt.update(g,s,p); return optax.apply_updates(p,u),s,l
    r=np.random.default_rng(seed)
    for e in range(ep):
        o=r.permutation(n); l=[]
        for i in range(st): b=o[i*bs:(i+1)*bs]; key,k=jax.random.split(key); p,s,v=step(p,s,T[b],M[b],G[b],Y[b],k); l.append(float(v))
        if e%4==3: print('  ',e,np.mean(l),flush=True)
    return p
def groups(n,mn=3,sc=.7,ban=()):
    "runs of neighbouring labels whose EA is at least twice what the network expects: [[(part index, EA, expected)]]"
    P=pickle.load(open('/tmp/full/res/qty_model.pkl','rb'))['nets']; i=np.where(DN==n)[0]; F=feats(i,set(ban)|{n}); z=np.mean([np.asarray(jax.nn.softmax(fwd(p,*F))) for p in P],0)
    s=np.log(z.max(1)+1e-9)-np.log(z[np.arange(len(i)),Q[i]]+1e-9); out=[]; c=[]
    for a in range(len(i)+1):
        r=R[i[a]] if a<len(i) else None; b=CL[z[a].argmax()] if r else 0
        if r and s[a]>sc and 2*b<=r['q']: c.append((r['i'],r['q'],b))
        else:
            if len(c)>=mn: out.append(c)
            c=[]
    return out
if __name__=='__main__':
    ns=sorted(set(DN)-{HOLD,OLD}); r=np.random.default_rng(0); r.shuffle(ns); te=ns[:55]; tr=ns[55:]; I=lambda s:np.where(np.isin(DN,s))[0]
    itr,ite=I(tr),I(te); A=feats(itr,{HOLD,OLD}); B=feats(ite,{HOLD,OLD}); P=[train(*A,Q[itr],s) for s in range(3)]
    pr=lambda F:np.mean([np.asarray(jax.nn.softmax(fwd(p,*F))) for p in P],0); z=pr(B); y=Q[ite]
    print('held-out accuracy',(z.argmax(1)==y).mean(),'copy nearest',(B[0][:,0,14:].argmax(1)==y).mean(),'majority of 16',(B[0][:,:,14:].sum(1).argmax(1)==y).mean())
    s=lambda z,q:np.log(z.max(1)+1e-9)-np.log(z[np.arange(len(q)),q]+1e-9)     # how much less likely the written EA is than the best one
    raw=np.array([R[i]['q'] for i in ite]); dbl=np.array([ci(2*q) for q in raw]); sc=s(z,y); sb=s(z,dbl); r5=np.array([ci(5*q) for q in raw]); s5=s(z,r5)
    th={}
    for per in(1,2,5,10): t=np.sort(sc)[::-1][per*len(te)]; th[per]=t; print('false marks/drawing',per,'x2 caught',round((sb>t).mean(),3),'x5 caught',round((s5>t).mean(),3),'threshold',round(float(t),2))
    for nm,n in(('1221',OLD),('1223',HOLD)):
        i=I([n]); F=feats(i,{HOLD,OLD}); z=pr(F); sc=s(z,Q[i]); o=np.argsort(-sc); print(nm,len(i),{per:int((sc>t).sum()) for per,t in th.items()})
        W={(2.0,908.6,545.2),(2.0,527.0,185.9),(2.3,870.0,847.2),(2.3,870.0,99.3),(2.3,870.0,82.6),(3.0,870.0,97.6),(2.0,788.4,418.4),(2.0,270.0,200.0)}
        for k,j in enumerate(o):
            p=R[i[j]]['p']; w=(p['t'],p['L'],p['W']) in W
            if k<10 or w: print('   ',k+1,round(float(sc[j]),2),p['txt'].replace('\n',' '),p['L'],p['W'],'pred',CL[z[j].argmax()],'<<<' if w else '')
    pickle.dump(dict(nets=jax.tree.map(np.asarray,P),th=th,test=te),open('/tmp/full/res/qty_model.pkl','wb'))
