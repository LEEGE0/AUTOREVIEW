import pickle,collections,numpy as np,sys,copy,random
sys.path.insert(0,'/tmp/full'); import nr1,review
R=pickle.load(open('res/nr1.pkl','rb'))
for r in R:
    if r['lv']>=1 and r['ndoc']<3: r['lv']=0; r['st']='근거부족'
    if r['lv']==2 and r['ndoc']<5: r['lv']=1
c=collections.Counter((r['st'],r['lv']) for r in R); print(sorted(c.items(),key=lambda x:-x[1]))
pickle.dump(R,open('res/nr2.pkl','wb'))
# synthetic errors on normal parts
random.seed(0); ok=[i for i,r in enumerate(R) if r['st']=='정상' and r['ndoc']>=3 and len(nr1.IT[i][3]['C'])>=2]
S=random.sample(ok,min(1500,len(ok)))
def inj(g,kind):
    g=copy.deepcopy(g); C=[c for c in g['C'] if round(c[2],1) not in (0.5,1.5,2.0)]
    if not C: return None
    c=random.choice(C); i=g['C'].index(c)
    if kind=='move10': g['C'][i]=(c[0]+10,c[1],c[2])
    if kind=='move2': g['C'][i]=(c[0]+2,c[1],c[2])
    if kind=='miss': g['C'].pop(i)
    if kind=='dia': g['C'][i]=(c[0],c[1],round(c[2]+1,1))
    return g
def work(a):
    i,kind=a; n,pi,t,g=nr1.IT[i]; h=inj(g,kind)
    if h is None: return None
    r=review.check(h,nr1.others(i)[:200]); return r['lv']
if __name__=='__main__':
    from multiprocessing import Pool
    for kind in ('move10','move2','miss','dia'):
        with Pool(4) as p: L=[x for x in p.map(work,[(i,kind) for i in S]) if x is not None]
        L=np.array(L); print(kind,len(L),'flagged %.1f%%'%(100*(L>=1).mean()),'strong %.1f%%'%(100*(L==2).mean()))
