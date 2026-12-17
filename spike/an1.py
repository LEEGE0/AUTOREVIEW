import pickle,re,collections,os,math,sys
sys.path.insert(0,'/tmp/spike'); import cl
idx={}
for l in open('/tmp/full/index.txt'):
    n,r,e,f=l.rstrip('\n').split('|',3)
    if os.path.exists('/tmp/full/out/%s.pkl'%n): idx[n]=f
def meta(f):
    p=f.split('/'); month=p[-3]; grp=p[-2]; name=p[-1][:-4]
    base=re.sub(r'\s*\(\d\)$','',name); base=re.sub(r'\)$','',base) if base.endswith('))') else base
    m=re.match(r'^(\d{4})-(.*?)(?:-?\s*(열반도|최종|수정|변경)\s*(\d*))?$',base)
    date=m.group(1); body=m.group(2).strip(' -'); rev=(m.group(3) or '',int(m.group(4) or 0))
    typ='PKO' if 'PKO' in body else 'PKI' if 'PKI' in body else '옥내외' if '옥내외' in body else '옥외' if '옥외' in body else '옥내' if '옥내' in body else '기타'
    cust=re.split(r'\s*-?\s*(?:PKO|PKI|옥내외|옥외|옥내)',body)[0].strip(' -')
    cust=cust.replace('E&I','').replace('이앤아이','').replace('SY(한우리)','한우리').replace('파워텍','').strip()
    mm=re.search(r'(\d+)\s*면',body); faces=int(mm.group(1)) if mm else None
    return dict(month=month,grp=grp,name=name,date=date,body=body,rev=rev,typ=typ,cust=cust,faces=faces)
M={n:meta(f) for n,f in idx.items()}
# dedupe revisions of same job
best={}
for n,m in M.items():
    k=(m['date'],m['body'])
    order={'':0,'열반도':1,'수정':2,'변경':2,'최종':3}
    s=(order[m['rev'][0]],m['rev'][1])
    if k not in best or s>best[k][0]: best[k]=(s,n)
keep=set(n for s,n in best.values())
DOCS={}
for n in sorted(keep):
    G,T,D=pickle.load(open('/tmp/full/out/%s.pkl'%n,'rb'))
    C=cl.clusters(G); parts=[]; used=[]
    for x,y,t,h in T:
        th=cl.TH.search(t)
        if not th: continue
        bestc=None;bd=400
        for c in C:
            dx=max(c[0]-x,0,x-c[2]); dy=max(c[1]-y,0,y-c[3]); d=math.hypot(dx,dy)
            if d<bd: bd=d;bestc=c
        m=cl.PN.search(t); q=cl.QT.search(t)
        pn=m.group(1).strip() if m else None
        if pn: pn=re.sub(r'\s+\d(\.\d)?\s*[tT]?\s*\d*$','',pn).strip(); pn=re.sub(r'\s+',' ',pn)
        if bestc:
            w,hh=bestc[2]-bestc[0],bestc[3]-bestc[1]
            parts.append(dict(pn=pn,t=float(th.group(1)),q=int(q.group(1) or q.group(2)) if q else None,L=round(max(w,hh),1),W=round(min(w,hh),1),nh=bestc[5],txt=t,bb=bestc[:4]))
            used.append(bestc[:4])
        else: parts.append(dict(pn=pn,t=float(th.group(1)),q=None,L=None,W=None,nh=0,txt=t,bb=None))
    # assembly dims: linear dims not inside a part cluster
    def inpart(px,py):
        for b in used:
            if b[0]-120<=px<=b[2]+120 and b[1]-120<=py<=b[3]+120: return True
        return False
    adims=set(); alld=0
    for d in D:
        if not d[6].startswith('DIMENSION_LINEAR') and not d[6].startswith('DIMENSION_ALIGNED'): continue
        alld+=1
        if d[0]>=250 and not (inpart(d[1],d[2]) or inpart(d[3],d[4])): adims.add(round(d[0],1))
    views=[t for x,y,t,h in T if 'VIEW' in t.upper()]
    DOCS[n]=dict(meta=M[n],parts=parts,adims=sorted(adims),ndim=alld,ntext=len(T),nent=len(G),nviews=len(views))
pickle.dump(DOCS,open('/tmp/full/res/docs.pkl','wb'))
print('files',len(idx),'jobs after dedupe',len(DOCS))
print(collections.Counter(d['meta']['typ'] for d in DOCS.values()))
print(collections.Counter(d['meta']['month'] for d in DOCS.values()))
print('custs',len(set(d['meta']['cust'] for d in DOCS.values())), collections.Counter(d['meta']['cust'] for d in DOCS.values()).most_common(40))
tot=sum(len(d['parts']) for d in DOCS.values()); ok=sum(1 for d in DOCS.values() for p in d['parts'] if p['L']); pn=sum(1 for d in DOCS.values() for p in d['parts'] if p['L'] and p['pn'])
print('labels',tot,'matched',ok,'with pn',pn)
print('adims per doc median',sorted(len(d['adims']) for d in DOCS.values())[len(DOCS)//2], 'docs w/ views',sum(1 for d in DOCS.values() if d['nviews']))
print('entities',sum(d['nent'] for d in DOCS.values()),'dims',sum(d['ndim'] for d in DOCS.values()))
