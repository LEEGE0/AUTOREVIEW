import pickle,collections,numpy as np,random,sys
sys.path.insert(0,'/tmp/full'); import review,hp
O=review.load(); rng=random.Random(7)
items=[(pn,i) for pn,v in O.items() for i in range(len(v))]; rng.shuffle(items)
def mut(g,kind,rng):
    C=list(g['C']); real=[i for i,c in enumerate(C) if round(c[2],1) not in (0.5,1.5,2.0)]; marks=[i for i,c in enumerate(C) if round(c[2],1) in (1.5,2.0)]
    if kind in ('타공 10mm 이동','타공 2mm 이동','타공 1개 누락','타공 지름 변경'):
        if not real: return None
        i=rng.choice(real); x,y,d=C[i]
        if kind=='타공 10mm 이동': C[i]=(x+10,y,d)
        elif kind=='타공 2mm 이동': C[i]=(x,y+2,d)
        elif kind=='타공 지름 변경': C[i]=(x,y,d+2)
        else: C.pop(i)
        return dict(g,C=C)
    if kind=='절곡 마킹 3mm 이동':
        if not marks: return None
        i=rng.choice(marks); x,y,d=C[i]; C[i]=(x+3,y+3,d); return dict(g,C=C)
    if kind=='길이 10mm 변경': return dict(g,w=g['w']+10)
    if kind=='폭 5mm 변경': return dict(g,h=g['h']+5)
KINDS=['타공 10mm 이동','타공 2mm 이동','타공 1개 누락','타공 지름 변경','절곡 마킹 3mm 이동','길이 10mm 변경','폭 5mm 변경']
st=collections.defaultdict(collections.Counter); n=0
for pn,i in items:
    if n>=2500: break
    doc,g=O[pn][i]; others=[(m,t) for m,t in O[pn] if m!=doc]
    r=review.check(g,others)
    if r['st']!='정상' or r['why'].startswith('타공 수만'): continue
    n+=1
    for k in KINDS:
        g2=mut(g,k,rng)
        if g2 is None: continue
        r2=review.check(g2,others); st[k]['n']+=1; st[k]['flag']+=r2['lv']>=1; st[k]['strong']+=r2['lv']==2; st[k]['tol']+=r2['why'].startswith('타공 수만')
pickle.dump({k:dict(v) for k,v in st.items()},open('res/inject.pkl','wb'))
print('parts',n)
for k in KINDS: v=st[k]; print(k,v['n'],'flagged',round(100*v['flag']/v['n'],1),'strong',round(100*v['strong']/v['n'],1),'hidden by 4/6/8 tolerance',v['tol'])
