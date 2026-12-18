import pickle,sys,collections,numpy as np,torch,torch.nn as nn,random
torch.manual_seed(0); np.random.seed(0); random.seed(0); torch.set_num_threads(4)
DOCS=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
TY=sorted(set(d['meta']['typ'] for d in DOCS.values())); CU=sorted(set(d['meta']['cust'] for d in DOCS.values()))
FN=sorted(set(k for d in DOCS.values() for k in d['feats']))
MAXC=160
class Ranker(nn.Module):
    def __init__(s,npn,nf):
        super().__init__(); s.pe=nn.Embedding(npn+1,16); s.te=nn.Embedding(len(TY),4)
        s.m=nn.Sequential(nn.Linear(nf+16+4+1,96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,1))
    def forward(s,X,pn,ty,side,mask):
        ctx=torch.cat([s.pe(pn),s.te(ty),side[:,None]],1)[:,None,:].expand(-1,X.shape[1],-1)
        z=s.m(torch.cat([X,ctx],2)).squeeze(2); return z.masked_fill(~mask,-1e9)
class Reg(nn.Module):
    def __init__(s,npn,ng):
        super().__init__(); s.pe=nn.Embedding(npn+1,32); s.te=nn.Embedding(len(TY),4); s.ce=nn.Embedding(len(CU),8)
        s.m=nn.Sequential(nn.Linear(32+4+8+ng,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,2))
    def forward(s,pn,ty,cu,g): return s.m(torch.cat([s.pe(pn),s.te(ty),s.ce(cu),g],1))
def gfeat(n):
    d=DOCS[n]; v=np.zeros(len(FN)+1,dtype=np.float32)
    for i,f in enumerate(FN):
        E=d['feats'].get(f)
        if E: v[i]=max(E)/3000
    v[-1]=(d['meta']['faces'] or 1)/10
    return v
ALL=[]
for fold in range(5):
    S=pickle.load(open('/tmp/full/nn/fold%d.pkl'%fold,'rb'))
    pns=sorted(set(r['pn'] for r in S if not r['test'])); PI={p:i+1 for i,p in enumerate(pns)}
    nf=S[0]['c'][0][1].shape[1] if len(S[0]['c'][0][0]) else 45
    for r in S:
        for c in r['c']:
            if len(c[0]): nf=c[1].shape[1]; break
    def pack(rows):
        X=[];M=[];Y=[];P=[];T=[];SD=[];idx=[]
        for ri,r in enumerate(rows):
            for side,(vals,x,lab,mode) in enumerate(r['c']):
                if len(vals)==0: continue
                k=min(len(vals),MAXC)
                if lab>=MAXC: lab=-1
                xx=np.zeros((MAXC,nf),dtype=np.float32); xx[:k]=x[:k]; mm=np.zeros(MAXC,dtype=bool); mm[:k]=True
                X.append(xx);M.append(mm);Y.append(lab);P.append(PI.get(r['pn'],0));T.append(TY.index(DOCS[r['doc']]['meta']['typ']));SD.append(float(side));idx.append((ri,side))
        return torch.tensor(np.stack(X)),torch.tensor(np.stack(M)),torch.tensor(Y),torch.tensor(P),torch.tensor(T),torch.tensor(SD),idx
    tr=[r for r in S if not r['test']]; te=[r for r in S if r['test']]
    Xt,Mt,Yt,Pt,Tt,St,_=pack(tr); keep=Yt>=0
    Xt,Mt,Yt,Pt,Tt,St=Xt[keep],Mt[keep],Yt[keep],Pt[keep],Tt[keep],St[keep]
    net=Ranker(len(pns),nf); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4); N=len(Yt)
    for ep in range(12):
        perm=torch.randperm(N); tot=0
        for i in range(0,N,256):
            b=perm[i:i+256]; pn=Pt[b].clone(); pn[torch.rand(len(b))<0.15]=0   # pn dropout so unseen-ish pn still works
            loss=nn.functional.cross_entropy(net(Xt[b],pn,Tt[b],St[b],Mt[b]),Yt[b]); opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()*len(b)
    net.eval(); Xe,Me,Ye,Pe,Te,Se,idx=pack(te)
    with torch.no_grad(): pr=torch.softmax(net(Xe,Pe,Te,Se,Me),1)
    top=pr.argmax(1); conf=pr.max(1).values
    res={}
    for j,(ri,side) in enumerate(idx): res[(ri,side)]=(bool(top[j]==Ye[j]) and Ye[j]>=0, float(conf[j]), te[ri]['c'][side][0][int(top[j])])
    # regression baseline
    def rp(rows):
        return (torch.tensor([PI.get(r['pn'],0) for r in rows]),torch.tensor([TY.index(DOCS[r['doc']]['meta']['typ']) for r in rows]),torch.tensor([CU.index(DOCS[r['doc']]['meta']['cust']) for r in rows]),torch.tensor(np.stack([gfeat(r['doc']) for r in rows])),torch.tensor(np.log(np.array([r['true'] for r in rows],dtype=np.float32))))
    a=rp(tr); b=rp(te); reg=Reg(len(pns),len(FN)+1); opt=torch.optim.AdamW(reg.parameters(),lr=2e-3,weight_decay=1e-5); N=len(tr)
    for ep in range(60):
        perm=torch.randperm(N)
        for i in range(0,N,256):
            k=perm[i:i+256]; loss=nn.functional.smooth_l1_loss(reg(a[0][k],a[1][k],a[2][k],a[3][k]),a[4][k],beta=0.01); opt.zero_grad(); loss.backward(); opt.step()
    reg.eval()
    with torch.no_grad(): pp=torch.exp(reg(b[0],b[1],b[2],b[3])).numpy()
    for ri,r in enumerate(te):
        L,W=r['true']; ok=(ri,0) in res and (ri,1) in res
        mode_ok=ok and abs(r['c'][0][3]-L)<=0.5 and abs(r['c'][1][3]-W)<=0.5
        ALL.append(dict(pn=r['pn'],doc=r['doc'],true=(L,W),nn_ok=ok and res[(ri,0)][0] and res[(ri,1)][0],nn_conf=(res[(ri,0)][1]*res[(ri,1)][1]) if ok else 0.0,nn_pred=(res[(ri,0)][2],res[(ri,1)][2]) if ok else None,
            cand_has=ok and r['c'][0][2]>=0 and r['c'][1][2]>=0, mode_ok=mode_ok, rule_ok=r['rule'][0], rule_v=r['rule'][1],
            reg_pred=(float(pp[ri,0]),float(pp[ri,1])), reg05=abs(pp[ri,0]-L)<=0.5 and abs(pp[ri,1]-W)<=0.5, reg1p=abs(pp[ri,0]-L)<=0.01*L and abs(pp[ri,1]-W)<=0.01*W, has=ok))
    print('fold',fold,len(te),'nn',round(np.mean([x['nn_ok'] for x in ALL[-len(te):]]),3),'rule',round(np.mean([x['rule_ok'] for x in ALL[-len(te):]]),3),'mode',round(np.mean([x['mode_ok'] for x in ALL[-len(te):]]),3),flush=True)
    del S,Xt,Xe
pickle.dump(ALL,open('/tmp/full/nn/result.pkl','wb'))
