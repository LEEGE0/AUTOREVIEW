# the plate-end rule of asmbox: a group whose drawn place needs the plate to move by 8..50 to fit both ends, and fits nowhere without moving
import sys,glob,os,pickle,numpy as np
SH=[10,12.5,15,20,25,30,35]
def pairs(lo,hi,gap): 
    if not len(lo) or not len(hi): return np.zeros(0)
    d=lo[:,None]-hi[None]; i,j=np.where(abs(d)<=gap); return (lo[i]+hi[j])/2
def flat(e):
    "both raw ends of the flat pattern drawn at one common move, for a part that is bent = an unfolded copy, not the assembly"
    return any(n>2 and len(a) and len(b) and (abs(a[:,None]-b[None])<=.6).any() for _,_,a,b,n in e)
def sym(e,d,tol=3):
    a,b=e[2]+d,e[3]+d; a=a[(a>5)&(a<60)]; b=b[(b<-5)&(b>-60)]
    return len(a)>0 and len(b)>0 and (abs(a[:,None]+b[None])<=tol).any()
def verdict(q,d=(0,0),gap=7,ok=6,maxpl=99,size=None,z=None):
    "(state, move, axis, place) ; d = extra move of the group in the parts list"
    best=None; seen=False
    if len(q)>maxpl: return None
    V=[(x,flat(x[3])) for x in q]
    for (o,x,y,e),fl in V:
        if fl: continue
        s=[pairs(e[k][0]+d[k],e[k][1]+d[k],gap) for k in(0,1)]; k_=[k for k in(0,1) if len(s[k])]
        if not k_: continue
        seen=True; m=[s[k][abs(s[k]).argmin()] for k in k_]
        if max(abs(a) for a in m)<=ok: return ('ok',0,None,(x,y))
        j=int(np.argmax(np.abs(m))); 
        if len(m)==2 and min(abs(a) for a in m)>ok: continue        # wrong place rather than a wrong hole
        k=k_[j]
        if size is not None and size[k]<210: continue                # a narrow strip folded lengthwise: the drawn width is not the listed one
        if size is not None and z is not None and (z[3+k]<60 or z[1+k]>size[k]-60): continue     # on a folded flange: another plane
        if sym(e[k],d[k]): return ('ok',0,None,(x,y))                # both ends folded by the same amount
        if any(len(e[k][r]) and (abs(e[k][r]+d[k])<=.6).any() for r in(2,3)): continue   # one raw end already on its line: a similar flat part
        if 8<=abs(m[j])<=50 and (best is None or abs(m[j])<abs(best[1])): best=('moved',float(m[j]),k_[j],(x,y),len(m))
    return best or (('none',0,None,None) if seen else None)
if __name__=='__main__':
    te=set(pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']); F={os.path.basename(f)[:-4]:pickle.load(open(f,'rb')) for f in glob.glob('/tmp/nn/box/*.pkl')}; CW=('2cee1c48f819','4b492895f449'); F={k:v for k,v in F.items() if isinstance(v,list)}
    for gap in(3,7):
        for maxpl in(4,99):
            rng=np.random.default_rng(0); N=0;tot=0;fa=0;hit=0;right=0;okn=0; dr=[n for n in F if n in te and n not in CW]
            for n in dr:
                for p,g,z,how,q in F[n]:
                    tot+=1; a=verdict(q,gap=gap,maxpl=maxpl)
                    if a is None: continue
                    N+=1; okn+=a[0]=='ok'; fa+=a[0]=='moved'; d=float(rng.choice(SH))*(1 if rng.random()<.5 else -1); k=0
                    b=verdict(q,(d,0) ,gap=gap,maxpl=maxpl); hit+=b is not None and b[0]=='moved'; right+=b is not None and b[0]=='moved' and abs(b[1]-d)<=5
            print('gap',gap,'maxplaces',maxpl,'|',len(dr),'drawings, groups drawn',tot,'plate seen',N,'fits',okn,'| false/drawing',round(fa/max(len(dr),1),2),'moved flagged',round(hit/max(N,1),3),'right size',round(right/max(N,1),3))
    for n in CW:
        print(n)
        for p,g,z,how,q in F[n]:
            a=verdict(q)
            if a and (a[0]=='moved' or (p['L'],p['W'])==(1125.4,317.8)): print('  ',p['L'],p['W'],p['bb'][0]//1,z,how,len(q),a)
