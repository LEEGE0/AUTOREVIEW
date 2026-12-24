# final door check: exact match / drawn as symbol / nothing drawn there  (+ clutter rate by shifting)
import pickle,collections,numpy as np,sys
from scipy.spatial import cKDTree
import dv1,dv2
D=dv1.D
def grp(n):
    t=D[n]['meta']['typ']; return 'PKI/옥내' if t in('PKI','옥내') else t
def work(n,doors):
    T,L,C,A=dv2.load(n); bbs=[p['bb'] for p in D[n]['parts'] if p.get('bb')]; V=dv1.views(n,T,L,C); trees={}
    rs=np.random.RandomState(abs(hash(n))%2**31); out=[]
    for x in doors:
        vi=x['vi']
        if vi not in trees:
            P=dv2.pts(L,C,A,V[vi][1],maxlen=400); m=np.zeros(len(P),bool)
            for q in bbs: m|=(P[:,0]>=q[0]-5)&(P[:,0]<=q[2]+5)&(P[:,1]>=q[1]-5)&(P[:,1]<=q[3]+5)
            trees[vi]=cKDTree(P[~m])
        a,f,dx,dy=x['pl']; G=dv1.tr(x['xy'],a,f)+[dx,dy]; tr=trees[vi]; res=[]
        for o in x['ob']:
            Q=G[o['idx']]; cov=float((tr.query(Q)[0]<=25).mean()); sh={}
            for s in (50,100,200):
                ang=rs.rand()*2*np.pi; sh[s]=float((tr.query(Q+[s*np.cos(ang),s*np.sin(ang)])[0]<=25).mean())
            res.append((cov,sh))
        out.append((x['doc'],x['pi'],res))
    return out
if __name__=='__main__':
    conf=pickle.load(open('res/dv5b.pkl','rb')); by=collections.defaultdict(list)
    for x in conf: by[x['doc']].append(x)
    from multiprocessing import Pool
    with Pool(4) as p: R=p.starmap(work,list(by.items()),chunksize=2)
    M={(d,pi):res for r in R for d,pi,res in r}
    for x in conf:
        for o,(cov,sh) in zip(x['ob'],M[(x['doc'],x['pi'])]): o['cov']=cov; o['sh']=sh
    # learn per kind (leave own drawing out): share exact, share "nothing drawn"
    tot=collections.defaultdict(lambda:[0,0,0,set()]); own=collections.defaultdict(lambda:[0,0,0])
    for x in conf:
        for o in x['ob']:
            k=(grp(x['doc']),o['sig']); e=o['fr']>=.7; z=(not e) and o['cov']<.5
            tot[k][0]+=1; tot[k][1]+=e; tot[k][2]+=z; tot[k][3].add(x['doc']); w=own[(x['doc'],k)]; w[0]+=1; w[1]+=e; w[2]+=z
    for x in conf:
        for o in x['ob']:
            k=(grp(x['doc']),o['sig']); n=tot[k][0]-own[(x['doc'],k)][0]; e=tot[k][1]-own[(x['doc'],k)][1]; z=tot[k][2]-own[(x['doc'],k)][2]; nd=len(tot[k][3]-{x['doc']})
            o['kn']=n; o['ke']=e/n if n else None; o['kz']=z/n if n else None; known=n>=10 and nd>=3
            if o['fr']>=.7: o['v']='일치'
            elif o['cov']>=.5:
                o['v']='어긋남' if (known and o['ke']>=.9) else '기호로 그려짐'
            else:
                o['v']='원래 안 그리는 종류' if (known and o['kz']>=.5) else '자리에 아무것도 없음'
    pickle.dump(conf,open('res/dv6b.pkl','wb'))
    for g in ('PKO','옥외','PKI/옥내','ALL'):
        B=[x for x in conf if g=='ALL' or grp(x['doc'])==g]; O=[o for x in B for o in x['ob']]; c=collections.Counter(o['v'] for o in O)
        fl=[x for x in B if any(o['v'] in('어긋남','자리에 아무것도 없음') for o in x['ob'])]
        print(g,'doors',len(B),'objects',len(O),{k:'%d (%.1f%%)'%(v,100*v/len(O)) for k,v in c.most_common()},'| flagged doors %d (%.1f%%)'%(len(fl),100*len(fl)/len(B)),'drawings with flag',len(set(x['doc'] for x in fl)),'of',len(set(x['doc'] for x in B)))
        # detection estimate: objects that are 일치 or 기호 -> if moved by s, flagged when shifted coverage<.5 and kind not "원래 안 그리는"
        for s in (50,100,200):
            ok=[o for o in O if o['v'] in('일치','기호로 그려짐')]
            det=[(o['sh'][s]<.5 and not (o['kn']>=10 and o['kz']>=.5)) or (o['kn']>=10 and o['ke']>=.9) for o in ok]
            print('    moved %dmm: detected %.1f%% of %d drawn objects'%(s,100*np.mean(det),len(ok)))
        ex=[o for o in O if o['v']=='일치']; print('    small move (2~25mm) detectable only for kinds reliably drawn true: %.1f%% of all objects'%(100*np.mean([(o['kn']>=10 and o['ke']>=.9) for o in O])))
