import sys; sys.path.insert(0,'/tmp/full')
import asmrel as R,pickle,glob,os,collections,numpy as np
te=set(pickle.load(open('/tmp/full/res/pos_model.pkl','rb'))['test']); CW=('2cee1c48f819','4b492895f449'); F={}
for f in glob.glob('/tmp/nn/rel/*.pkl'):
    try: v=pickle.load(open(f,'rb'))
    except EOFError: continue
    if isinstance(v,list): F[os.path.basename(f)[:-4]]=v
    else: print(f,v)
def ev(dr,ok=lambda a,q:True):
    rng=np.random.default_rng(0); c=collections.Counter(); h=N=0; mk=[]
    for n in dr:
        for p,a,q,r in F[n]:
            if not ok(a,q): continue
            x=R.verdict(r); c[x[0]]+=1
            if x[0]=='moved': mk.append((n,p['L'],p['W'],a,q,x[1:],len(r)))
            if x[0]=='ok': N+=1; h+=R.verdict(r,(int(rng.integers(2)),float(rng.choice([10,12.5,15,20,25,30,35]))*rng.choice([-1,1])))[0]=='moved'
    return dict(drawings=len(dr),**c,marked=len({m[0] for m in mk}),caught=round(h/max(N,1),2)),mk
if __name__=='__main__':
    for nm,dr in(('train',[n for n in F if n not in te and n not in CW]),('test',[n for n in F if n in te]),('1221',[CW[0]]),('1223',[CW[1]])):
        if nm=='test' and len(sys.argv)<2: continue
        for l,f in(('all',lambda a,q:1),('circles>=2',lambda a,q:q[1]>=2),('circ>=2 anchor>=8',lambda a,q:q[1]>=2 and a[0]>=8)): r,mk=ev(dr,f); print(nm,l,r)
        print(*mk[:12],sep='\n')
