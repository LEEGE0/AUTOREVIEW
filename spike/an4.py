import pickle,re,collections,sys
sys.path.insert(0,'/tmp/full'); import an2b
from an2b import DOCS,occ,ndocs
SUF=re.compile(r'^(.*?)(\d{1,3})([A-Z]{0,2})$')
def fam(pn):
    m=SUF.match(pn)
    if not m or not m.group(1): return None,None
    return m.group(1)+'#'+m.group(3), int(m.group(2))
FAM=collections.defaultdict(list)   # fam -> (doc, s, L, W, pn)
for pn,v in occ.items():
    f,s=fam(pn)
    if f:
        for o in v: FAM[f].append((o[0],s,o[1],o[2],pn))
def rules_for(pn,side,exclude):
    """return list of candidate rules (kind,params,train_acc,n) learned without doc `exclude`"""
    S=[(o[0],o[side]) for o in occ.get(pn,[]) if o[0]!=exclude]; R=[]
    if len(S)>=3:
        c=collections.Counter(v for _,v in S); mv,mc=c.most_common(1)[0]; R.append(('const',mv,mc/len(S),len(S)))
        cc=collections.Counter()
        for n,v in S:
            for k in set(round(v-e,1) for e in DOCS[n]['adims'] if abs(v-e)<=400): cc[k]+=1
        if cc:
            cv,k=max(cc.items(),key=lambda x:(x[1],-abs(x[0])))
            if len(set(v for n,v in S if any(abs(v-cv-e)<=0.15 for e in DOCS[n]['adims'])))>=2:
                hit=0
                for n,v in S:
                    cs=[e+cv for e in DOCS[n]['adims']]
                    if cs and abs(min(cs,key=lambda x:abs(x-mv))-v)<=0.5: hit+=1
                R.append(('enc',(cv,mv),hit/len(S),len(S)))
    f,s=fam(pn)
    if f:
        FS=[(x[1],x[side+1]) for x in FAM[f] if x[0]!=exclude]
        if len(set(a for a,_ in FS))>=3:
            best=None
            for mul in (10,1,100):
                c=collections.Counter(round(v-mul*a,1) for a,v in FS); cv,k=c.most_common(1)[0]
                # must hold across >=3 different suffix values
                ns=len(set(a for a,v in FS if abs(v-mul*a-cv)<=0.15))
                if ns>=3 and (best is None or k>best[3]): best=('suf',(mul,cv,s),k/len(FS),k)
            if best: R.append(('suf',best[1],best[2],len(FS)))
    return R
def pick(R):
    if not R: return None
    pr={'const':2,'suf':1,'enc':0}
    return max(R,key=lambda r:(round(r[2],2),pr[r[0]]))
def predict(r,n):
    if r[0]=='const': return r[1]
    if r[0]=='suf': mul,c,s=r[1]; return round(mul*s+c,1)
    c,mv=r[1]; cs=[e+c for e in DOCS[n]['adims']]
    return round(min(cs,key=lambda x:abs(x-mv)),1) if cs else None
def verdict(rl,rw):
    a=min(rl[2],rw[2]); nmin=min(rl[3],rw[3])
    return 'G' if a>=0.95 and nmin>=4 else 'W' if a>=0.8 else 'R'
if __name__=='__main__':
    res=collections.Counter(); kinds=collections.Counter()
    for pn,v in occ.items():
        for n,L,W,t,q in v:
            rl=pick(rules_for(pn,1,n)); rw=pick(rules_for(pn,2,n))
            if rl is None or rw is None: res[('N',None)]+=1; continue
            a=predict(rl,n); b=predict(rw,n); hit=a is not None and b is not None and abs(a-L)<=0.5 and abs(b-W)<=0.5
            res[(verdict(rl,rw),hit)]+=1; kinds[(rl[0],rw[0],hit)]+=1
    tot=sum(res.values()); print(dict(res))
    for k in 'GWR':
        h=res[(k,True)]; m=res[(k,False)]; print(k,h+m,round(h/(h+m),3) if h+m else None, 'share',round((h+m)/tot,3))
    h=sum(v for (k,x),v in res.items() if x is True); m=sum(v for (k,x),v in res.items() if x is False)
    print('predicted',h+m,'hit',h,round(h/(h+m),3),'no rule',res[('N',None)],'overall incl. no-rule',round(h/tot,3))
    print(kinds.most_common(12))
