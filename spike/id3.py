# quantity, missing part and 품번 mismatch by shape identity (thickness + size class), no 품번 needed
import pickle,collections,re,random,numpy as np
import id1,cl
from id1 import D,docs,IT,SC,PN,TYPE,KEY,POS
def qty(p):
    if p.get('q'): return p['q']
    m=cl.QT.search(p.get('txt') or ''); return int(m.group(1) or m.group(2)) if m else None
npn=lambda s:re.sub(r'[\s\-/]','',(s or '').replace('KIKI-','KI-').upper())
RAW=collections.defaultdict(lambda:collections.defaultdict(list)); LOOSE=collections.defaultdict(list)
for n in docs:
    for i,p in enumerate(D[n]['parts']):
        k=POS.get((n,i)); q=qty(p)
        if k is None: LOOSE[n].append((p['t'],q,npn(p.get('pn'))))
        else: RAW[n][SC[k]].append((k,q))
df=collections.Counter(s for n in docs for s in RAW[n]); IDS=[s for s,v in df.items() if v>=8]; ix={s:i for i,s in enumerate(IDS)}
Q=np.zeros((len(docs),len(IDS)+2)); BAD=np.zeros_like(Q,bool)
for a,n in enumerate(docs):
    for s,v in RAW[n].items():
        if s in ix: BAD[a,ix[s]]=any(q is None for _,q in v); Q[a,ix[s]]=sum(q or 0 for _,q in v)
    Q[a,-2]=1; Q[a,-1]=D[n]['meta']['faces'] or 0
Q[BAD]=0; P=Q>0
passed=lambda n,s:any(TYPE[k] for k,_ in RAW[n][s])
UP=collections.defaultdict(collections.Counter)      # usual 품번 of a size class, used only to recognise labels without a linked outline
for s,pn in zip(SC,PN):
    if pn: UP[s][npn(pn)]+=1
def verdict(n,s,q,pred,share,m):
    if pred is None or share<.9: return None
    if q==pred: return '정상'
    grp=collections.Counter()      # different 품번 or different hole patterns can share one size: another variant next to the usual one is not a quantity error
    for k,v in RAW[n][s]: grp[(npn(PN[k]),len(IT[k][3]['C']))]+=v or 0
    if len(grp)>1 and any(v==pred for v in grp.values()): return '정상'
    if q<pred and any(t==s[0] and (not pn or not UP[s] or pn in UP[s]) for t,_,pn in LOOSE[n]): return None    # label exists but its outline was not linked
    return '강' if share>=.95 and m>=20 else '약'
def quantity():
    M=Q.shape[1]; OUT=[]
    for j,s in enumerate(IDS):
        rows=np.where(P[:,j])[0]; votes=collections.defaultdict(list)
        for b in range(M):
            if b==j: continue
            x=Q[rows,b]; ok=x>0
            if ok.sum()<9: continue
            col=np.where(ok,np.round(Q[rows,j]/np.where(ok,x,1),4),0); cnt=collections.Counter(col[ok].tolist()); N=int(ok.sum())
            if cnt.most_common(1)[0][1]<.85*N-1: continue
            for e in np.where(ok)[0]:
                cc=cnt.copy(); cc[col[e]]-=1; r,m=cc.most_common(1)[0]
                if m>=.95*(N-1): votes[e].append((r*Q[rows[e],b],N-1))
        for e,a in enumerate(rows):
            n=docs[a]
            if passed(n,s): continue
            w=collections.Counter(round(v,2) for v,_ in votes[e]); T=sum(w.values()); pred,m=w.most_common(1)[0] if w else (None,0); ok=T>=5 and pred is not None and abs(pred-round(pred))<1e-6
            o=dict(doc=n,s=s,q=int(Q[a,j]),pred=int(pred) if ok else None,share=m/T if T else 0,n=T,nd=int(sum(P[:,j]))-1); o['v']=verdict(n,s,o['q'],o['pred'],o['share'],T); OUT.append(o)
    return OUT
def missing(a,hide=None):
    row=P[a].copy()
    if hide is not None: row[hide]=False
    B=np.where(row[:-2])[0]; oth=np.ones(len(docs),bool); oth[a]=False; X=P[oth].astype(np.float32); c=X[:,B].sum(0); B=B[c>=15]; c=c[c>=15]; out=[]
    if len(B)<5: return out
    f=((X[:,B].T@X[:,:-2]/c[:,None])>=.97).sum(0)/len(B)
    for j in ([hide] if hide is not None else np.where(~P[a][:-2]&~BAD[a][:-2])[0]):
        s=IDS[j]
        if f[j]<.5 or TY[j] or any(t==s[0] and (not pn or not UP[s] or pn in UP[s]) for t,_,pn in LOOSE[docs[a]]) : continue
        out.append((docs[a],s,float(f[j]),int(f[j]*len(B))))
    return out
TY=[np.mean([TYPE[k] is not None for n in docs for k,_ in RAW[n].get(s,())])>.5 for s in IDS]
def mismatch():
    """same size and same holes carry another 품번 in the other drawings, and this 품번 never has this size there"""
    g=collections.defaultdict(list); where=collections.defaultdict(lambda:collections.defaultdict(set))
    for k in range(len(IT)): g[(SC[k],KEY[k])].append(k)
    for k,pn in enumerate(PN):
        if pn: where[npn(pn)][SC[k]].add(IT[k][0])
    out=[]
    for ks in g.values():
        d=collections.defaultdict(set)
        for k in ks:
            if PN[k]: d[npn(PN[k])].add(IT[k][0])
        for k in ks:
            if not PN[k] or TYPE[k]: continue
            n=IT[k][0]; me=npn(PN[k]); c={x:len(v-{n}) for x,v in d.items()}; T=sum(c.values()); x=max(c,key=c.get)
            if T>=5 and x!=me and c[x]>=.95*T and c.get(me,0)==0 and not (where[me][SC[k]]-{n}): out.append((k,x,c[x],len(set().union(*where[me].values())-{n}) if where[me] else 0))
    return out
if __name__=='__main__':
    O=quantity(); c=collections.Counter(o['v'] for o in O); F=[o for o in O if o['v'] in('강','약')]; al=sum(not passed(n,s) for n in docs for s in RAW[n]); print(c,'drawings',len({o['doc'] for o in F}),'all',al,'judged %.1f%%'%(100*(c['정상']+len(F))/al))
    M=[m for a in range(len(docs)) for m in missing(a)]; print('missing',len(M)); [print('  ',D[n]['meta']['name'][:26],s,UP[s].most_common(1),round(f,2),b) for n,s,f,b in M]
    rs=np.random.RandomState(0); T=[(a,j) for a in range(len(docs)) for j in np.where(P[a][:-2])[0] if not TY[j]]; T=[T[i] for i in rs.choice(len(T),500,replace=False)]; print('missing caught %.1f%%'%(100*np.mean([bool(missing(a,j)) for a,j in T])))
    by={(o['doc'],o['s']):o for o in O}; A=[(n,s) for n in docs for s in RAW[n] if not passed(n,s)]; hit=collections.defaultdict(list)
    for i in rs.choice(len(A),5000,replace=False):
        n,s=A[i]; o=by.get((n,s)); hit[D[n]['meta']['typ']].append(bool(o and o['v']=='정상' and verdict(n,s,o['q']+1,o['pred'],o['share'],o['n'])))
    print('EA +1 caught %.1f%%'%(100*np.mean(sum(hit.values(),[]))),{t:round(100*np.mean(v)) for t,v in hit.items()})
    X=mismatch(); print('mismatch',len(X),'drawings',len({IT[k][0] for k,*_ in X})); print(collections.Counter((npn(PN[k]),x,c>=5,o>=3) for k,x,c,o in X).most_common(40))
    pickle.dump((O,M,X),open('res/id3.pkl','wb'))
