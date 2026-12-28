# how well the assembly check separates moved groups: the evidence curve of a clean group is simply shifted to imitate a move
import sys,glob,os,pickle,numpy as np,collections
SS=np.arange(-60,60.5,.5); SH=[10,12.5,15,20,25,30,35]; AA=np.abs(SS)
def curves(q):
    r=[]
    for o2,n2,o1,n1,full,pl in q:
        if full>=.8: continue
        o1=o1.astype(float); o2=o2.astype(float); z=(o1-o1.mean())/max(o1.std(),.7); f=np.where(o2>=4,o2/max(n2,1),0) if n2 else np.zeros(len(SS)); r.append((z,f,pl))
    return r
def judge(cs,d=0.):
    "score of 'fits only after a move' for a group whose list position is d further than drawn; (score, move, place)"
    k=int(round(d*2)); best=(-9,0,None); ok=False; near=-9
    for z,f,pl in cs:
        zz=np.roll(z,-k); ff=np.roll(f,-k); v=np.ones(len(SS),bool)
        if k>0: v[-k:]=False
        if k<0: v[:-k]=False
        w=zz+8*ff; n0=v&(AA<=4); fr=v&(AA>=7)&(AA<=50)
        if not n0.any(): continue
        a=w[n0].max(); near=max(near,a); j=np.where(fr)[0][w[fr].argmax()]; b=w[j]
        if b>best[0]: best=(b,SS[j],pl)
    return best[0]-0*near,near,best[1],best[2]
def load(ns): return {n:pickle.load(open('/tmp/nn/asm/%s.pkl'%n,'rb')) for n in ns}
if __name__=='__main__':
    te=pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']; ns=[n for n in te if os.path.exists('/tmp/nn/asm/%s.pkl'%n)]; R={n:v for n,v in load(ns).items() if isinstance(v,list)}; rng=np.random.default_rng(0); C=[];B=[]
    for n,v in R.items():
        for p,g,z,k,q in v:
            cs=curves(q)
            if not cs: continue
            a=judge(cs); C.append((a[0],a[1],n)); d=float(rng.choice(SH))*(1 if rng.random()<.5 else -1); b=judge(cs,d); B.append((b[0],b[1],abs(b[2]+d)<=4))
    C_=np.array([c[:2] for c in C]); B_=np.array([b[:2] for b in B]); H=np.array([b[2] for b in B]); print(len(R),'drawings',len(C),'groups drawn in the views; per drawing',round(len(C)/len(R),1))
    print('farthest/near quantiles clean',np.percentile(C_,[10,50,90],0).round(1).tolist(),'moved',np.percentile(B_,[10,50,90],0).round(1).tolist())
    for hi in(3,4,5,6,8):
        for lo in(1.5,2.5,3.5): 
            f=(C_[:,0]>=hi)&(C_[:,1]<lo); m=(B_[:,0]>=hi)&(B_[:,1]<lo); print(hi,lo,'false per drawing',round(f.sum()/len(R),2),'moved groups flagged',round(m.mean(),3),'with the right move',round((m&H).mean(),3))
    for n in('2cee1c48f819','4b492895f449'):
        v=pickle.load(open('/tmp/nn/asm/%s.pkl'%n,'rb')); print(n)
        r=[(judge(curves(q)),p['L'],p['W'],z,k) for p,g,z,k,q in v if curves(q)]; r.sort(key=lambda a:-(a[0][0]-max(a[0][1],0)))
        W={(2193.0,280.0),(1125.4,317.8),(2040.0,159.2),(2040.0,184.2),(1265.4,917.8),(1569.4,150.4)}
        for i,a in enumerate(r):
            if i<8 or (a[1],a[2]) in W and a[3][1]>45: print(' ',i+1,'far %.1f near %.1f move %s at %s'%a[0],a[1:], '<<<' if (a[1],a[2]) in W else '')
