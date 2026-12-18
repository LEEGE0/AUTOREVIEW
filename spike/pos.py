import pickle,collections,numpy as np,random,itertools
D=pickle.load(open('res/docs3.pkl','rb')); AS=pickle.load(open('res/assoc.pkl','rb'))
QOF={r[0]:r[2] for r in AS if r[1]>=0.4}
def load(n):
    R=pickle.load(open('ins/%s.pkl'%n,'rb')); d=D[n]
    bbs=[(i,p['bb']) for i,p in enumerate(d['parts']) if p.get('bb')]; B=np.array([b for _,b in bbs]) if bbs else np.zeros((0,4))
    asm=collections.defaultdict(list); part=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in R:
        nm=r[0]; w,h=r[7]-r[5],r[8]-r[6]; cx,cy=(r[5]+r[7])/2,(r[6]+r[8])/2
        if max(w,h)>4000: continue
        ins=np.where((B[:,0]-5<=cx)&(cx<=B[:,2]+5)&(B[:,1]-5<=cy)&(cy<=B[:,3]+5))[0] if len(B) else []
        if len(ins): part[bbs[ins[0]][0]][nm].append((cx,cy))
        else: asm[nm].append((cx,cy))
    return asm,part
if __name__=='__main__':
    docs=sorted(D); L={n:load(n) for n in docs}; pickle.dump({n:(dict(a),{k:dict(v) for k,v in p.items()}) for n,(a,p) in L.items()},open('res/pos.pkl','wb'))
    random.seed(0)
    def pd(P): return sorted(round(float(np.hypot(a[0]-b[0],a[1]-b[1])),1) for a,b in itertools.combinations(P,2))
    def test(P,Aq):
        if len(Aq)<2: return None
        A=np.array(Aq); d=np.sqrt(((A[:,None]-A[None])**2).sum(-1)); d=d[np.triu_indices(len(A),1)]
        return all(np.any(np.abs(d-x)<=1.0) for x in pd(P) if x>30)
    st=collections.Counter(); byq=collections.defaultdict(lambda:[0,0,0])
    for n in docs:
        asm,part=L[n]; other=L[random.choice([m for m in docs if m!=n])][0]
        for pi,bl in part.items():
            for p,P in bl.items():
                q=QOF.get(p, p if p in asm else None)
                if q is None or len(P)<2 or len(P)>12: continue
                if not any(x>30 for x in pd(P)): continue
                r=test(P,asm.get(q,[])); c=test(P,other.get(q,[]))
                st['n']+=1; st['asm_has']+=r is not None; st['match']+=bool(r); st['ctrl_has']+=c is not None; st['ctrl_match']+=bool(c)
                byq[q][0]+=1; byq[q][1]+=bool(r); byq[q][2]+=bool(c)
    print(dict(st)); print('match|has',round(st['match']/max(1,st['asm_has']),3),'control',round(st['ctrl_match']/max(1,st['ctrl_has']),3))
    for q,v in sorted(byq.items(),key=lambda x:-x[1][0])[:25]: print(q,v)
