import pickle,collections,math,random,numpy as np,torch,torch.nn as nn
torch.manual_seed(0); random.seed(0)
D=pickle.load(open('res/docs3.pkl','rb')); V=pickle.load(open('res/dev.pkl','rb')); _,fold=pickle.load(open('res/chnn3.pkl','rb'))
docs=sorted(D)
Q={n:collections.Counter() for n in docs}
for n in docs:
    for p in D[n]['parts']:
        if p.get('pn') and p.get('L'): Q[n][p['pn']]+=(p['q'] or 1)
df=collections.Counter(k for n in docs for k in V[n]['asm']); BL=[k for k,v in df.items() if v>=5]; bi={k:i for i,k in enumerate(BL)}; idf=np.array([math.log(len(docs)/df[k]) for k in BL],np.float32)
types=sorted(set(D[n]['meta']['typ'] for n in docs))
def fv(n):
    x=np.zeros(len(BL)+len(types)+3,np.float32)
    for k,c in V[n]['asm'].items():
        if k in bi: x[bi[k]]=math.log1p(c)
    m=D[n]['meta']; x[len(BL)+types.index(m['typ'])]=1; o=len(BL)+len(types); ad=D[n]['adims'] or [0]; x[o]=m['faces']/4; x[o+1]=max(ad)/3000; x[o+2]=len(ad)/40
    return x
X={n:fv(n) for n in docs}; U={n:X[n][:len(BL)]*idf for n in docs}; NR={n:np.linalg.norm(U[n]) or 1 for n in docs}
def sim(a,b): return float(U[a]@U[b])/(NR[a]*NR[b])+0.15*(D[a]['meta']['typ']==D[b]['meta']['typ'])+0.1*(D[a]['meta']['faces']==D[b]['meta']['faces'])+0.1*(D[a]['meta']['cust']==D[b]['meta']['cust'])
CL=[1,2,3,4,5,6,8,10,12,16]; cl=lambda q:min(range(len(CL)),key=lambda i:abs(CL[i]-q))
tot=collections.Counter()
for k in range(5):
    tr=[n for n in docs if fold[n]!=k]; te=[n for n in docs if fold[n]==k]
    pns=sorted({p for n in tr for p in Q[n]}); pi={p:i+1 for i,p in enumerate(pns)}
    has=collections.defaultdict(list)
    for n in tr:
        for p,q in Q[n].items(): has[p].append((n,q))
    def cand_feats(n,p,pool):
        oth=[(m,q) for m,q in has[p] if m!=n]
        if not oth: return None
        c=collections.Counter(q for m,q in oth); tot_=len(oth); S=sorted(oth,key=lambda t:-pool.setdefault((n,t[0]),sim(n,t[0])))[:5]
        f=[c.get(v,0)/tot_ for v in CL]+[sum(pool[(n,m)] for m,q in S if q==v)/max(1e-6,sum(pool[(n,m)] for m,q in S)) for v in CL]+[1.0 if S[0][1]==v else 0 for v in CL]+[math.log1p(tot_)/5]
        return np.array(f,np.float32),c.most_common(1)[0][0],S[0][1]
    pool={}; TR=[]
    for n in tr:
        for p,q in Q[n].items():
            r=cand_feats(n,p,pool)
            if r: TR.append((np.concatenate([r[0],X[n][len(BL):]]),pi[p],cl(q)))
    Xt=torch.tensor(np.stack([t[0] for t in TR])); Pt=torch.tensor([t[1] for t in TR]); Yt=torch.tensor([t[2] for t in TR])
    class M(nn.Module):
        def __init__(s): super().__init__(); s.e=nn.Embedding(len(pns)+1,8); s.f=nn.Sequential(nn.Linear(Xt.shape[1]+8,64),nn.ReLU(),nn.Dropout(0.2),nn.Linear(64,len(CL)))
        def forward(s,x,p): return s.f(torch.cat([x,s.e(p)],1))
    m=M(); opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=1e-3)
    for ep in range(60):
        m.train(); perm=torch.randperm(len(TR))
        for b in range(0,len(TR),512):
            i=perm[b:b+512]; pp=Pt[i].clone(); pp[torch.rand(len(i))<0.15]=0
            opt.zero_grad(); nn.functional.cross_entropy(m(Xt[i],pp),Yt[i]).backward(); opt.step()
    m.eval()
    for n in te:
        for p,q in Q[n].items():
            r=cand_feats(n,p,pool)
            if not r: tot['nohist']+=1; continue
            with torch.no_grad(): pr=torch.softmax(m(torch.tensor(np.concatenate([r[0],X[n][len(BL):]]))[None],torch.tensor([pi.get(p,0)])),1)[0]
            j=int(pr.argmax()); tot['n']+=1; tot['nn']+=CL[j]==q; tot['mode']+=r[1]==q; tot['sim']+=r[2]==q
            if float(pr[j])>=0.9: tot['hi']+=1; tot['hi_ok']+=CL[j]==q
print(dict(tot)); n=tot['n']; print('NN',round(100*tot['nn']/n,1),'most common',round(100*tot['mode']/n,1),'most similar',round(100*tot['sim']/n,1),'| conf>=0.9:',round(100*tot['hi']/n,1),'% of parts at',round(100*tot['hi_ok']/tot['hi'],1))
pickle.dump(dict(tot),open('res/qty.pkl','wb'))
