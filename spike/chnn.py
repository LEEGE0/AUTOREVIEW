import pickle,random,numpy as np,torch,torch.nn as nn,math
torch.manual_seed(0); random.seed(7)
D=pickle.load(open('/tmp/full/res/docs3.pkl','rb')); R=pickle.load(open('/tmp/full/res/ch.pkl','rb'))
PS={n:set(p['pn'] for p in d['parts'] if p.get('pn')) for n,d in D.items()}
AD={n:set(d['adims']) for n,d in D.items()}
SZ={n:set((p['pn'],p['L'],p['W']) for p in d['parts'] if p.get('pn') and p.get('L')) for n,d in D.items()}
def jac(a,b): return len(a&b)/max(1,len(a|b))
def feats(r):
    n=r['doc']; F=[]
    for c in r['c']:
        jp=[jac(PS[n],PS[m]) for m in c['docs']]; ja=[jac(AD[n],AD[m]) for m in c['docs']]; js=[jac(SZ[n]-{x for x in SZ[n] if x[0]==r['pn']},SZ[m]-{x for x in SZ[m] if x[0]==r['pn']}) for m in c['docs']]
        F.append([c['share'],math.log1p(c['n']),math.log1p(c['ntot']),math.log1p(c['mind'])/7,float(c['cust']),c['custshare'],c['typ'],c['faces'],c['later'],max(jp),np.mean(jp),max(ja),np.mean(ja),max(js),np.mean(js),math.log1p(c['nc'])/5,math.log1p(c['nl'])/6,len(r['c'])/10])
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
    for ep in range(15):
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
pickle.dump((res,fold),open('/tmp/full/res/chnn.pkl','wb'))
for k in ('hole','both'):
    print(k,'NN',round(100*np.mean([R[i]['c'][res[i][0]][k] for i in range(len(R))]),1),
      'most common',round(100*np.mean([max(r['c'],key=lambda c:c['share'])[k] for r in R]),1),
      'most similar drawing',round(100*np.mean([r['c'][int(X[i][:,13].argmax())][k] for i,r in enumerate(R)]),1),
      'oracle',round(100*np.mean([max(c[k] for c in r['c']) for r in R]),1))
S=sorted(range(len(R)),key=lambda i:-res[i][1])
for cov in (.3,.5,.6,.7,.8): 
    s=S[:int(len(S)*cov)]; print('top',cov,'both',round(100*np.mean([R[i]['c'][res[i][0]]['both'] for i in s]),1),'hole',round(100*np.mean([R[i]['c'][res[i][0]]['hole'] for i in s]),1),'conf>=',round(res[s[-1]][1],3))
multi=[i for i,r in enumerate(R) if len(r['c'])>1]
print('multi-pattern only',len(multi),'NN',round(100*np.mean([R[i]['c'][res[i][0]]['both'] for i in multi]),1),'common',round(100*np.mean([max(R[i]['c'],key=lambda c:c['share'])['both'] for i in multi]),1))
