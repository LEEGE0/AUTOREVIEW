import pickle,collections,sys
sys.path.insert(0,'/tmp/full'); import an4
from an4 import DOCS,occ
S=pickle.load(open('/tmp/full/res/src.pkl','rb')); ORIG={n:list(d['adims']) for n,d in DOCS.items()}
def run(name,keep):
    for n,d in DOCS.items(): d['adims']=[v for v in ORIG[n] if keep(S[n].get(round(v,1),{'N'}))]
    res=collections.Counter(); enc=[0,0]
    for pn,v in occ.items():
        for n,L,W,t,q in v:
            rl=an4.pick(an4.rules_for(pn,1,n)); rw=an4.pick(an4.rules_for(pn,2,n))
            if rl is None or rw is None: res[('N',None)]+=1; continue
            a=an4.predict(rl,n); b=an4.predict(rw,n); hit=a is not None and b is not None and abs(a-L)<=0.5 and abs(b-W)<=0.5
            res[(an4.verdict(rl,rw),hit)]+=1
            if 'enc' in (rl[0],rw[0]): enc[0]+=1; enc[1]+=hit
    h=sum(v for (k,x),v in res.items() if x is True); m=sum(v for (k,x),v in res.items() if x is False)
    g=res[('G',True)]+res[('G',False)]
    print(name,'| overall',round(100*h/(h+m),1),'| green share',round(100*g/sum(res.values()),1),'acc',round(100*res[('G',True)]/max(1,g),1),'| parts using a dimension rule',enc[0],'hit',round(100*enc[1]/max(1,enc[0]),1)); sys.stdout.flush()
run('all dims (as before)',lambda c:True)
run('without reference-only dims',lambda c:c!={'R'})
run('reference dims only',lambda c:'R' in c)
run('design-labelled or unlabelled frames only',lambda c:bool(c&{'D','O'}))
