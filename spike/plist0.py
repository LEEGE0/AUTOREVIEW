import pickle,collections,math,random,numpy as np,torch,torch.nn as nn
torch.manual_seed(0)
D=pickle.load(open('res/docs3.pkl','rb')); V=pickle.load(open('res/dev.pkl','rb')); _,fold=pickle.load(open('res/chnn2.pkl','rb'))
docs=sorted(D); rows,out=pickle.load(open('res/nopn.pkl','rb'))
PS={n:set() for n in docs}
for r in rows: PS[r[0]].add(r[2])
df=collections.Counter(k for n in docs for k in V[n]['asm']); BL=[k for k,v in df.items() if v>=5]; bi={k:i for i,k in enumerate(BL)}
types=sorted(set(D[n]['meta']['typ'] for n in docs))
def fv(n):
    x=np.zeros(len(BL)+len(types)+6,np.float32)
    for k,c in V[n]['asm'].items():
        if k in bi: x[bi[k]]=math.log1p(c)
    m=D[n]['meta']; x[len(BL)+types.index(m['typ'])]=1; o=len(BL)+len(types)
    ad=D[n]['adims'] or [0]; x[o]=m['faces']/4; x[o+1]=max(ad)/3000; x[o+2]=len(ad)/40; x[o+3]=np.median(ad)/2000; x[o+4]=sum(V[n]['asm'].values())/500; x[o+5]=len(V[n]['asm'])/200
    return x
X={n:fv(n) for n in docs}
idf=np.array([math.log(len(docs)/df[k]) for k in BL],np.float32)
def sim(a,b):
    u=X[a][:len(BL)]*idf; v=X[b][:len(BL)]*idf; c=float(u@v)/((np.linalg.norm(u)*np.linalg.norm(v)) or 1)
    return c+0.15*(D[a]['meta']['typ']==D[b]['meta']['typ'])+0.1*(D[a]['meta']['cust']==D[b]['meta']['cust'])+0.05*(D[a]['meta']['faces']==D[b]['meta']['faces'])
def prf(pred,true):
    tp=len(pred&true); return tp,len(pred),len(true)
tot=collections.defaultdict(lambda:np.zeros(3)); perdoc=collections.defaultdict(list); PRED={}
for k in range(5):
    tr=[n for n in docs if fold[n]!=k]; te=[n for n in docs if fold[n]==k]
    cnt=collections.Counter(p for n in tr for p in PS[n]); PN=[p for p,c in cnt.items() if c>=3]; pi={p:i for i,p in enumerate(PN)}
    Y=np.zeros((len(tr),len(PN)),np.float32)
    for i,n in enumerate(tr):
        for p in PS[n]:
            if p in pi: Y[i,pi[p]]=1
    Xt=torch.tensor(np.stack([X[n] for n in tr])); Yt=torch.tensor(Y)
    m=nn.Sequential(nn.Dropout(0.2),nn.Linear(Xt.shape[1],256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,len(PN))); opt=torch.optim.AdamW(m.parameters(),lr=2e-3,weight_decay=1e-3)
    for ep in range(300):
        m.train(); opt.zero_grad(); l=nn.functional.binary_cross_entropy_with_logits(m(Xt),Yt); l.backward(); opt.step()
    m.eval()
    for n in te:
        S=sorted(tr,key=lambda t:-sim(n,t)); true=PS[n]
        r=prf(PS[S[0]],true); tot['가장 비슷한 도면 1건 복사']+=r
        w=collections.Counter(); sw=0
        for t in S[:5]:
            s=sim(n,t); sw+=s
            for p in PS[t]: w[p]+=s
        knn={p for p,v in w.items() if v/sw>=0.5}; r=prf(knn,true); tot['비슷한 도면 5건 다수결']+=r
        with torch.no_grad(): pr=torch.sigmoid(m(torch.tensor(X[n])[None]))[0].numpy()
        nnp={PN[i] for i in np.where(pr>=0.5)[0]}; r=prf(nnp,true); tot['신경망']+=r
        both={p for p in set(PN)|set(w) if 0.5*(pr[pi[p]] if p in pi else 0)+0.5*(w.get(p,0)/sw)>=0.5}; r=prf(both,true); tot['신경망+다수결']+=r
        perdoc[D[n]['meta']['typ']].append(2*r[0]/max(1,r[1]+r[2])); PRED[n]=(both,{p:float(0.5*(pr[pi[p]] if p in pi else 0)+0.5*(w.get(p,0)/sw)) for p in set(PN)|set(w)})
for k,(tp,npd,nt) in tot.items(): print(k,'정밀도',round(100*tp/npd,1),'재현율',round(100*tp/nt,1),'F1',round(100*2*tp/(npd+nt),1))
print({t:(len(v),round(100*np.mean(v),1)) for t,v in perdoc.items()})
pickle.dump(PRED,open('res/plist0.pkl','wb')); pickle.dump({k:v.tolist() for k,v in tot.items()},open('res/plist0_tot.pkl','wb'))
# confidence bands for combined
hi=[0,0];mid=[0,0]
for n,(b,sc) in PRED.items():
    for p,s in sc.items():
        if s>=0.9: hi[0]+=1; hi[1]+=p in PS[n]
        elif s>=0.5: mid[0]+=1; mid[1]+=p in PS[n]
print('score>=0.9',hi,round(100*hi[1]/hi[0],1),'0.5-0.9',mid,round(100*mid[1]/mid[0],1),'true total',sum(len(PS[n]) for n in PRED))
