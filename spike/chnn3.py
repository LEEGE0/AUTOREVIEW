import pickle,random,numpy as np,torch,torch.nn as nn,math
torch.manual_seed(0); random.seed(7)
D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); R=pickle.load(open('/tmp/full/res/ch.pkl','rb'))
PS={n:set(p['pn'] for p in d['parts'] if p.get('pn')) for n,d in D.items()}
AD={n:set(d['adims']) for n,d in D.items()}
SZ={n:set((p['pn'],p['L'],p['W']) for p in d['parts'] if p.get('pn') and p.get('L')) for n,d in D.items()}
V=pickle.load(open('/tmp/full/res/dev.pkl','rb')); AS=pickle.load(open('/tmp/full/res/assoc.pkl','rb'))
import collections
df=collections.Counter(k for v in V.values() for k in v['asm']); idf={k:math.log(len(V)/v) for k,v in df.items()}
AV={n:{k:math.log1p(c)*idf[k] for k,c in V[n]['asm'].items() if df[k]>=3} for n in V}
NR={n:math.sqrt(sum(x*x for x in v.values())) or 1 for n,v in AV.items()}
def cos(a,b): 
    A_,B_=AV[a],AV[b]
    if len(A_)>len(B_): A_,B_=B_,A_
    return sum(x*B_.get(k,0) for k,x in A_.items())/(NR[a]*NR[b])
QOF={r[0]:r[2] for r in AS if r[1]>=0.4}
POS=pickle.load(open('/tmp/full/res/pos.pkl','rb'))
import itertools
ADC={}
def adist(n,q):
    if (n,q) not in ADC:
        A=np.array(POS[n][0].get(q,[]))[:60]
        if len(A)<2: ADC[n,q]=None
        else:
            d=np.sqrt(((A[:,None]-A[None])**2).sum(-1)); ADC[n,q]=np.sort(d[np.triu_indices(len(A),1)])
    return ADC[n,q]
def ppos(m,pn):
    for i,p in enumerate(D[m]['parts']):
        if p.get('pn')==pn and p.get('bb'): return POS[m][1].get(i,{})
    return {}
def postest(n,m,pn):
    tot=0;ok=0;cnt_ok=0;cnt_tot=0
    for p,P in ppos(m,pn).items():
        q=QOF.get(p, p if p in POS[n][0] else None)
        if q is None: continue
        cnt_tot+=1; cnt_ok+=len(POS[n][0].get(q,[]))>=1
        if len(P)<2 or len(P)>12: continue
        ds=[float(np.hypot(a[0]-b[0],a[1]-b[1])) for a,b in itertools.combinations(P,2)]; ds=[x for x in ds if x>30]
        if not ds: continue
        d=adist(n,q); tot+=1
        if d is None: continue
        idx=np.searchsorted(d,ds); good=True
        for x,i in zip(ds,idx):
            if not ((i<len(d) and abs(d[i]-x)<=1) or (i>0 and abs(d[i-1]-x)<=1)): good=False; break
        ok+=good
    return (ok/tot if tot else 0.5, float(tot>0), cnt_ok/cnt_tot if cnt_tot else 0.5)
def pbag(m,pn,nc,nl):
    best=None
    for i,p in enumerate(D[m]['parts']):
        if p.get('pn')==pn and p.get('bb'):
            b=V[m]['pb'].get(i,{})
            if best is None: best=b
    return best or {}
def jac(a,b): return len(a&b)/max(1,len(a|b))
def feats(r):
    n=r['doc']; F=[]
    bags=[pbag(c['docs'][0],r['pn'],c['nc'],c['nl']) for c in r['c']]
    keys=set(k for b in bags for k in b); var=[k for k in keys if len(set(b.get(k,0) for b in bags))>1 and k in QOF]
    qs=[QOF[k] for k in var]
    ci=-1
    for c in r['c']:
        jp=[jac(PS[n],PS[m]) for m in c['docs']]; ja=[jac(AD[n],AD[m]) for m in c['docs']]; js=[jac(SZ[n]-{x for x in SZ[n] if x[0]==r['pn']},SZ[m]-{x for x in SZ[m] if x[0]==r['pn']}) for m in c['docs']]
        ci+=1; cs=[cos(n,m) for m in c['docs']]
        dq=min((sum(abs(V[n]['asm'].get(q,0)-V[m]['asm'].get(q,0)) for q in qs) for m in c['docs']),default=0) if qs else 0
        own=sum(1 for k in bags[ci] if k in QOF and V[n]['asm'].get(QOF[k],0)>0)/max(1,sum(1 for k in bags[ci] if k in QOF))
        pt=postest(n,c['docs'][0],r['pn'])
        F.append([pt[0],pt[1],pt[2],max(cs),float(np.mean(cs)),math.log1p(dq),float(bool(qs)),own,c['share'],math.log1p(c['n']),math.log1p(c['ntot']),math.log1p(c['mind'])/7,float(c['cust']),c['custshare'],c['typ'],c['faces'],c['later'],max(jp),np.mean(jp),max(ja),np.mean(ja),max(js),np.mean(js),math.log1p(c['nc'])/5,math.log1p(c['nl'])/6,len(r['c'])/10])
    return np.array(F,np.float32)
docs=sorted(D); random.shuffle(docs); fold={n:i%5 for i,n in enumerate(docs)}
X=[feats(r) for r in R]; print('feats done')
class M(nn.Module):
    def __init__(s,nf): super().__init__(); s.f=nn.Sequential(nn.Linear(nf,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(s,x): return s.f(x).squeeze(-1)
res=[None]*len(R)
for k in range(5):
    tr=[i for i,r in enumerate(R) if fold[r['doc']]!=k and len(r['c'])>1 and any(c['both'] for c in r['c'])]
    te=[i for i,r in enumerate(R) if fold[r['doc']]==k]
    m=M(X[0].shape[1]); opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-4)
    for ep in range(10):
        random.shuffle(tr); tot=0
        for b in range(0,len(tr),64):
            loss=0
            for i in tr[b:b+64]:
                s=m(torch.from_numpy(X[i])); y=torch.tensor([bool(c['both']) for c in R[i]['c']])
                loss=loss-(torch.logsumexp(s[y],0)-torch.logsumexp(s,0))
            opt.zero_grad(); (loss/64).backward(); opt.step(); tot+=float(loss)
    m.eval()
    with torch.no_grad():
        for i in te:
            p=torch.softmax(m(torch.from_numpy(X[i])),0).numpy(); j=int(p.argmax()); res[i]=(j,float(p[j]))
    print('fold',k,'nn both',np.mean([R[i]['c'][res[i][0]]['both'] for i in te]),'share',np.mean([max(R[i]['c'],key=lambda c:c['share'])['both'] for i in te]))
pickle.dump((res,fold),open('/tmp/full/res/chnn3.pkl','wb'))
for k in ('hole','both'):
    print(k,'NN',round(100*np.mean([R[i]['c'][res[i][0]][k] for i in range(len(R))]),1),
      'most common',round(100*np.mean([max(r['c'],key=lambda c:c['share'])[k] for r in R]),1),
      'most similar device layout',round(100*np.mean([r['c'][int(X[i][:,3].argmax())][k] for i,r in enumerate(R)]),1),
      'oracle',round(100*np.mean([max(c[k] for c in r['c']) for r in R]),1))
S=sorted(range(len(R)),key=lambda i:-res[i][1])
for cov in (.3,.5,.6,.7,.8): 
    s=S[:int(len(S)*cov)]; print('top',cov,'both',round(100*np.mean([R[i]['c'][res[i][0]]['both'] for i in s]),1),'hole',round(100*np.mean([R[i]['c'][res[i][0]]['hole'] for i in s]),1),'conf>=',round(res[s[-1]][1],3))
multi=[i for i,r in enumerate(R) if len(r['c'])>1]
print('multi-pattern only',len(multi),'NN',round(100*np.mean([R[i]['c'][res[i][0]]['both'] for i in multi]),1),'common',round(100*np.mean([max(R[i]['c'],key=lambda c:c['share'])['both'] for i in multi]),1))
