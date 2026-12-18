import pickle,collections,glob,numpy as np
D=pickle.load(open('/tmp/full/res/docs3.pkl','rb'))
def build():
    out={}
    for n,d in D.items():
        R=pickle.load(open('/tmp/full/ins/%s.pkl'%n,'rb'))
        bbs=[(i,p['bb']) for i,p in enumerate(d['parts']) if p.get('bb')]
        B=np.array([b for _,b in bbs]) if bbs else np.zeros((0,4))
        asm=collections.Counter(); pb=collections.defaultdict(collections.Counter); pos=[]
        for r in R:
            nm=r[0]; w,h=r[7]-r[5],r[8]-r[6]; cx,cy=(r[5]+r[7])/2,(r[6]+r[8])/2
            if max(w,h)>4000: continue
            if len(B):
                ins=np.where((B[:,0]-5<=cx)&(cx<=B[:,2]+5)&(B[:,1]-5<=cy)&(cy<=B[:,3]+5))[0]
            else: ins=[]
            if len(ins): pb[bbs[ins[0]][0]][nm]+=1
            elif max(w,h)>=40 and r[9]>=5: asm[nm]+=1; pos.append((nm,cx,cy,w,h))
        out[n]=dict(asm=asm,pb=dict(pb),pos=pos)
    return out
if __name__=='__main__':
    V=build(); pickle.dump(V,open('/tmp/full/res/dev.pkl','wb'))
    df=collections.Counter(k for v in V.values() for k in v['asm']); print('asm block names',len(df),'in>=10 docs',sum(1 for v in df.values() if v>=10))
    named=[(k,v) for k,v in df.most_common() if not k.startswith('A$') and not k.startswith('*')]; print(named[:60])
    print('mean asm blocks/doc',np.mean([sum(v['asm'].values()) for v in V.values()]))
