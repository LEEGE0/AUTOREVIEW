import pickle,collections,sys,random,numpy as np
sys.path.insert(0,'/tmp/full'); import an4
DOCS=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
FN=sorted(set(k for d in DOCS.values() for k in d['feats'])); FI={k:i for i,k in enumerate(FN)}
NF=14+len(FN)
docs=sorted(DOCS); rnd=random.Random(7); sh=docs[:]; rnd.shuffle(sh); K=5; FOLD={n:i%K for i,n in enumerate(sh)}
MI={'05월':5,'06월':6,'07월':7,'08월':8,'09월':9,'10월':10,'11월':11,'12월':12}
OCC=collections.defaultdict(list)
for n,d in DOCS.items():
    seen=set()
    for p in d['parts']:
        if p['pn'] and p['L']:
            k=(p['pn'],p['L'],p['W'])
            if k in seen: continue
            seen.add(k); OCC[p['pn']].append((n,p['L'],p['W']))
dimfeat={}
for n,d in DOCS.items():
    m={}
    for e in d['adims']:
        v=np.zeros(len(FN),dtype=np.float32)
        for f,E in d['feats'].items():
            if any(abs(e-a)<=0.15 for a in E): v[FI[f]]=1
        m[e]=v
    dimfeat[n]=m
def cands(pn,n,side,tr):
    """tr: list of (doc,val) training occurrences of pn for this side, excluding doc n"""
    if len(tr)<1: return [],[]
    meta=DOCS[n]['meta']; tot=len(tr)
    vc=collections.Counter(v for _,v in tr); mode=vc.most_common(1)[0][0]
    sc=[(m,v) for m,v in tr if DOCS[m]['meta']['cust']==meta['cust']]; st=[(m,v) for m,v in tr if DOCS[m]['meta']['typ']==meta['typ']]
    sct=[(m,v) for m,v in sc if DOCS[m]['meta']['typ']==meta['typ']]
    cc=collections.Counter(v for _,v in sc); ct=collections.Counter(v for _,v in st); cct=collections.Counter(v for _,v in sct)
    C={}
    for r,(v,k) in enumerate(vc.most_common(5)):
        f=np.zeros(NF,dtype=np.float32); f[0]=1; f[2]=k/tot; f[3]=cc[v]/len(sc) if sc else 0; f[4]=ct[v]/len(st) if st else 0; f[5]=cct[v]/len(sct) if sct else 0
        f[6]=1 if sc else 0; f[7]=r/4; rec=min(abs(MI[DOCS[m]['meta']['month']]-MI[meta['month']]) for m,x in tr if x==v); f[8]=rec/7; f[12]=v/3000; f[13]=min(tot,30)/30
        C[round(v,1)]=f
    oc=collections.Counter()
    for m,v in tr:
        for c in set(round(v-e,1) for e in DOCS[m]['adims'] if abs(v-e)<=400): oc[c]+=1
    for c,k in sorted(oc.items(),key=lambda x:(-x[1],abs(x[0])))[:3]:
        if k<2: continue
        for e in DOCS[n]['adims']:
            val=round(e+c,1)
            if val<=20: continue
            f=C.get(val)
            if f is None: f=np.zeros(NF,dtype=np.float32); f[12]=val/3000; f[13]=min(tot,30)/30; C[val]=f
            f[1]=1; f[9]=max(f[9],k/tot); f[10]=abs(c)/400; f[11]=e/3000
            f[14:]=np.maximum(f[14:],dimfeat[n][e])
    vals=list(C); X=np.stack([C[v] for v in vals]); X[:,8]=np.where(X[:,0]>0,X[:,8],1.0)
    md=np.abs(np.array(vals)-mode)/max(mode,1); X=np.concatenate([X,np.minimum(md,2)[:,None].astype(np.float32)],1)
    return vals,X
def build(fold):
    test=set(n for n in docs if FOLD[n]==fold)
    TR={pn:[o for o in v if o[0] not in test] for pn,v in OCC.items()}
    # rule baseline with train-only data
    an4.DOCS=DOCS; an4.occ={pn:[(o[0],o[1],o[2],0,0) for o in v] for pn,v in TR.items() if v}
    F=collections.defaultdict(list)
    for pn,v in an4.occ.items():
        f,s=an4.fam(pn)
        if f:
            for o in v: F[f].append((o[0],s,o[1],o[2],pn))
    an4.FAM=F
    S=[]
    for pn,v in OCC.items():
        tr_all=TR[pn]
        for n,L,W in v:
            istest=n in test
            row=dict(pn=pn,doc=n,test=istest,true=(L,W),c=[])
            for side,tv in ((1,L),(2,W)):
                tr=[(o[0],o[side]) for o in tr_all if o[0]!=n]
                vals,X=cands(pn,n,side,tr)
                lab=-1
                for i,x in enumerate(vals):
                    if abs(x-tv)<=0.5: lab=i; break
                mode=collections.Counter(x for _,x in tr).most_common(1)[0][0] if tr else None
                row['c'].append((vals,X,lab,mode))
            if istest:
                rl=an4.pick(an4.rules_for(pn,1,None)); rw=an4.pick(an4.rules_for(pn,2,None))
                if rl and rw:
                    a=an4.predict(rl,n); b=an4.predict(rw,n)
                    row['rule']=(a is not None and b is not None and abs(a-L)<=0.5 and abs(b-W)<=0.5, an4.verdict(rl,rw))
                else: row['rule']=(False,'N')
            S.append(row)
    pickle.dump(S,open('/tmp/full/nn/fold%d.pkl'%fold,'wb')); return fold,len(S)
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(5) as p: print(p.map(build,range(K)))
