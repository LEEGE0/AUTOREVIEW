# quantity check: learn "A is always r x B" relations from the other drawings, then test the EA label of each part in this drawing.
# items = 품번, or thickness+size for parts without 품번. Doors and wide unnamed plates (바닥판/천장판, user 2026-12-28) are not judged.
import pickle,collections,numpy as np
import cl
D=pickle.load(open('res/docs3.pkl','rb')); docs=sorted(D)
DOOR={(r[0],r[1]) for r in pickle.load(open('res/dcls_all.pkl','rb')) if r[7]>=0.5}
DFAM=('KI-56A','KI-56B','KI-55E')
def qty(p):
    if p.get('q'): return p['q']
    m=cl.QT.search(p.get('txt') or ''); return int(m.group(1) or m.group(2)) if m else None
def plate(p): s,l=sorted((p['L'],p['W'])); return s>=290 and l/s<=4
def isdoor(n,i,p): return (n,i) in DOOR or (p.get('pn') or '').startswith(DFAM)
FLOOR=('KI-08A','KI-08B')   # user 2026-12-28 (확인 17): the only 품번 families of the 12 shown that are 바닥판/천장판
_NS=collections.defaultdict(set)
for d in D.values():
    for p in d['parts']:
        if p.get('pn') and p.get('L') and not p['pn'].startswith(FLOOR+DFAM): _NS[(p['t'],round(p['L']),round(p['W']))].add(p['pn'])
def floor(p):
    """바닥판/천장판: named family, or wide unnamed plate that is not the same size as a named other part"""
    if p.get('pn'): return p['pn'].startswith(FLOOR)
    if not p.get('L') or not plate(p): return False
    return not any((p['t'],round(p['L'])+a,round(p['W'])+b) in _NS for a in (-1,0,1) for b in (-1,0,1))
def passed(n,i,p): return isdoor(n,i,p) or floor(p)
def items():
    raw=collections.defaultdict(lambda:collections.defaultdict(list)); loose=collections.defaultdict(list)
    for n in docs:
        for i,p in enumerate(D[n]['parts']):
            q=qty(p)
            if p.get('pn'): raw[n][('P',p['pn'])].append((i,q))
            elif p.get('L'): raw[n][('U',p['t'],round(p['L']),round(p['W']))].append((i,q))
            else: loose[n].append((p['t'],q))
    return raw,loose
RAW,LOOSE=items()
df=collections.Counter(k for n in docs for k in RAW[n]); IDS=[k for k,v in df.items() if v>=8]; ix={k:i for i,k in enumerate(IDS)}
Q=np.zeros((len(docs),len(IDS)+2)); BADQ=np.zeros_like(Q,bool); SKIP=set()
for a,n in enumerate(docs):
    for k,v in RAW[n].items():
        if k in ix:
            if any(q is None for i,q in v): BADQ[a,ix[k]]=True
            Q[a,ix[k]]=sum(q or 0 for i,q in v)
            if any(passed(n,i,D[n]['parts'][i]) for i,q in v): SKIP.add(k)
    Q[a,-2]=1; Q[a,-1]=D[n]['meta']['faces'] or 0
Q[BADQ]=0
if __name__=='__main__':
    P=Q>0; N=len(docs); M=Q.shape[1]; OUT=[]; MISS=[]
    for j,k in enumerate(IDS):
        if k in SKIP: continue
        rows=np.where(P[:,j])[0]; others=[b for b in range(M) if b!=j]
        S=P[rows][:,others]; R=np.where(S,Q[rows][:,[j]]/np.where(S,Q[rows][:,others],1),0)
        # per partner: most common ratio and its count, leaving out one drawing at a time
        R=np.round(R,4); votes=collections.defaultdict(list)
        for c,b in enumerate(others):
            col=R[:,c]; v=col[col>0]
            if len(v)<9: continue
            cnt=collections.Counter(v.tolist()); top=cnt.most_common(2)
            if top[0][1]<.85*len(v)-1: continue
            for e in np.where(col>0)[0]:
                cc=cnt.copy(); cc[col[e]]-=1; r,m=cc.most_common(1)[0]; n1=len(v)-1
                if n1>=8 and m/n1>=.95: votes[e].append((r*Q[rows[e],b],m/n1,n1,b,r))
        for e,row in enumerate(rows):
            V=votes.get(e,[]); q=Q[row,j]; w=collections.Counter()
            for x in V: w[round(x[0],2)]+=1
            tot=sum(w.values()); pred,m=(w.most_common(1)[0] if w else (None,0))
            ok=tot>=5 and m/tot>=.8 and abs(pred-round(pred))<1e-6
            OUT.append(dict(doc=docs[row],k=k,q=q,n=tot,share=m/tot if tot else 0,pred=pred if ok else None,why=sorted([x for x in V if round(x[0],2)==pred],key=lambda x:-x[2])[:4]))
        # missing part: partners that come with it in >=97% of other drawings
    pickle.dump((OUT,IDS),open('res/qt1.pkl','wb'))
    J=[o for o in OUT if o['pred'] is not None]; F=[o for o in J if o['pred']!=o['q']]
    print('items',len(OUT),'judged',len(J),'%.1f%%'%(100*len(J)/len(OUT)),'agree',len(J)-len(F),'flag',len(F),'drawings',len({o['doc'] for o in F}))
    for g in 'PU': q=[o for o in OUT if o['k'][0]==g]; print(g,len(q),'judged',sum(o['pred'] is not None for o in q),'flag',sum(o['pred'] is not None and o['pred']!=o['q'] for o in q))
    print(collections.Counter((o['q'],o['pred']) for o in F).most_common(20)); print(collections.Counter(D[o['doc']]['meta']['name'][:20] for o in F).most_common(20))
