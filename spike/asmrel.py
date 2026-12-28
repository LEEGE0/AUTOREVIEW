# hole groups of one part against each other in the assembly views: one group fixes the place of the part, the other groups must be drawn at their listed offset.
import sys,os,pickle,collections,numpy as np; sys.path.insert(0,'/tmp/full')
import asmpos as A,asmbox as B
LIM=60
class Idx:
    "view points by kind (diameter, or -1 for line ends), sorted along each axis"
    def __init__(s,v):
        s.d={}; k=np.round(v.C[:,2],1) if len(v.C) else np.zeros(0)
        for d in np.unique(k): s.d[d]=s.mk(np.unique(v.C[k==d][:,:2],axis=0))
        s.d[-1.]=s.mk(v.E)
    def mk(s,X): return [(lambda Y:(Y[:,1-ax],Y[:,ax]))(X[np.argsort(X[:,1-ax])]) for ax in(0,1)]
    def shifts(s,g,d,ax):
        "moves of the group along the axis at which >=95% of its points are drawn"
        h=collections.Counter(); n=len(g); miss=0; al=int(n*.05)
        for p,k in zip(g,d):
            q=s.d.get(round(float(k),1)); 
            if q is None: miss+=1; c=()
            else:
                u,w=q[ax]; i,j=np.searchsorted(u,[p[1-ax]-.7,p[1-ax]+.7]); z=w[i:j]-p[ax]; c={int(round(t)) for t in z[abs(z)<=LIM]}; miss+=not c
            if miss>al: return []
            for t in {x+e for x in c for e in(-1,0,1)}: h[t]+=1
        r=sorted(t for t,m in h.items() if m>=n-al); out=[]
        for t in r:
            if out and t-out[-1][-1]<=1: out[-1].append(t)
            else: out.append([t])
        return [float(np.mean(o)) for o in out]
def bends(P,w,h):
    "outermost bend marks (d 2 circles) near each end of each axis: what lies outside them is on a folded flange"
    r=[]
    for k,s in((0,w),(1,h)):
        o=P[:,1-k]; so=(h,w)[k]; m=P[(P[:,2]==2.)&((o<90)|(o>so-90))][:,k]; lo=m[(m>8)&(m<min(120,s/3))]; hi=m[(m<s-8)&(m>max(s-120,s*2/3))]; r.append((lo.min() if len(lo) else 0,hi.max() if len(hi) else s))
    return r
def run(n,parts,prim=None,v=None):
    v=v or A.View(n,parts,prim); R=[]
    if v.T is None or len(v.A)<200: return R
    v.bm=B.bitmap(v.A); ix=Idx(v); memo={}
    for i,(w,h,P,rf) in enumerate(A.allparts(v)):
        if len(P)<8 or w>3500 or min(w,h)<100: continue
        b=bends(P,w,h); G=[]
        for I in A.split(P,w,h):
            g=P[I]; g=g[g[:,2]!=2.]
            if len(g)<4 or any(g[:,k].min()<b[k][0] or g[:,k].max()>b[k][1] or g[:,k].min()<2 or g[:,k].max()>(w,h)[k]-2 for k in(0,1)): continue
            G.append(g)
        if len(G)<2: continue
        G.sort(key=lambda g:-len(g)); pl=[]
        for a,g in enumerate(G[:4]):                       # the anchor: the biggest group that has few places
            key=g.tobytes(); pl=memo[key] if key in memo else memo.setdefault(key,B.places(v,g))
            if 0<len(pl)<=40: break
        else: continue
        ends=[]; cn=np.array([[0,0,-1.],[w,h,-1.],[0,h,-1.],[w,0,-1.]])
        for bi,q in enumerate(G):
            if bi==a: continue
            r=[]
            for o,t in pl:
                x=A.orient(q[:,:2],o)+t; s=[]
                for k in(0,1):
                    ax=(1-k) if o&4 else k; sg=-1 if o&(1<<k) else 1; s.append([sg*z for z in ix.shifts(x,q[:,2],ax)])
                r.append((o,A.rnd(t[0]),A.rnd(t[1]),s[0],s[1]))
            R.append((v.list[i],(len(G[a]),)+tuple(A.rnd(z) for z in (G[a][:,0].min(),G[a][:,1].min(),G[a][:,0].max(),G[a][:,1].max())),(len(q),int((q[:,2]>0).sum()))+tuple(A.rnd(z) for z in(q[:,0].min(),q[:,1].min(),q[:,0].max(),q[:,1].max())),r))
    return R
def verdict(r,d=None,OK=1.5):
    "d=(axis,move) imitates a move of the group in the parts list"
    S=[]
    for o,x,y,sx,sy in r:
        s=[sx,sy]
        if d: s=[[z+d[1] for z in s[d[0]]] if k==d[0] else [] for k in(0,1)]
        S.append((s,x,y))
    if any(abs(z)<=OK for s,_,_ in S for q in s for z in q): return ('ok',0,None,None)
    c=[(z,k,(x,y)) for s,x,y in S for k in(0,1) for z in s[k] if 5<=abs(z)<=45]      # 50 is the common hole pitch: a neighbouring variant, not a move
    if not c: return ('none',0,None,None) if not any(q for s,_,_ in S for q in s) else ('unclear',0,None,None)
    u={(round(z),k) for z,k,_ in c}; z,k,p=c[0]
    return ('moved',z,k,p) if all(abs(a-z)<=1.5 and e==k for a,e in u) else ('unclear',0,None,None)
def check(n,parts):
    "[(part, (points,x0,y0,x1,y1), move, axis)] groups drawn in the assembly 5..45 away from their listed place relative to the part's main group"
    r=[]
    for p,a,q,pl in run(n,parts):
        if q[1]<2: continue
        x=verdict(pl)
        if x[0]=='moved': r.append((p,(q[0],)+tuple(q[2:]),x[1],x[2]))
    return r
def job(a):
    n,parts,o=a
    try: R=[({k:x[0].get(k) for k in('txt','pn','t','L','W','bb')},)+tuple(x[1:]) for x in run(n,parts)]
    except Exception as e: R=repr(e)
    pickle.dump(R,open(o,'wb')); return n,len(R) if isinstance(R,list) else R
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs('/tmp/nn/rel',exist_ok=True); D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); O=pickle.load(open('/tmp/one_2cee1c48f819/res/docs3.pkl','rb')); te=pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']; CW='4b492895f449'
    J=[('2cee1c48f819',O['2cee1c48f819']['parts']),(CW,D[CW]['parts'])]+[(n,D[n]['parts']) for n in sorted(D) if n not in te and n!=CW]+[(n,D[n]['parts']) for n in te]
    J=[(n,p,'/tmp/nn/rel/%s.pkl'%n) for n,p in J if not os.path.exists('/tmp/nn/rel/%s.pkl'%n)]
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    with Pool(4) as p:
        for n,k in p.imap_unordered(job,J): print(n,k,flush=True)
