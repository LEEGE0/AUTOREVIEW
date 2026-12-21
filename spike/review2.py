import pickle,collections,numpy as np
RV=pickle.load(open('res/review.pkl','rb')); D=pickle.load(open('res/docs3.pkl','rb'))
def fam(pn): return pn.split('-')[0]+'-'+pn.split('-')[1][:3] if '-' in pn and len(pn.split('-'))>1 else pn
def marksonly(r):
    X=list(r.get('only_this',[]))+list(r.get('only_past',[])); return len(X)>0 and all(round(float(x[2]),1) in (1.5,2.0) for x in X)
def post(rs):
    """adds r['grp']: '일괄변경' when >=3 parts of one family in the drawing differ in the same way; user verdicts applied."""
    g=collections.defaultdict(list)
    for r in rs:
        r['grp']=None
        if r['lv']>=1:
            sig=(fam(r['pn']),r['st'],marksonly(r) if r['st']=='타공' else None,len(r.get('only_this',[]))+len(r.get('only_past',[])) if r['st']=='타공' else None)
            g[sig].append(r)
    for sig,v in g.items():
        if sig[1]!='치수' and len({x['pn'] for x in v})>=3:
            for x in v: x['grp']='일괄변경'
    for r in rs:   # user verdict 2026-12-21: a size not seen before is a different job-specific part, not an error
        if r['st']=='치수': r['grp']='제외(크기 다름)'
    for r in rs:   # user verdict 2026-12-21: KI-12E without bend marks is the new normal
        if r['lv']>=1 and r['pn'].startswith('KI-12E') and r['st']=='타공' and marksonly(r): r['grp']='정상(사용자 판정)'
    return rs
if __name__=='__main__':
    c=collections.Counter(); per=[]
    for n,rs in RV.items():
        post(rs); per.append((sum(r['lv']==2 and not r['grp'] for r in rs),sum(r['lv']==1 and not r['grp'] for r in rs),sum(r['grp']=='일괄변경' for r in rs)))
        for r in rs:
            if r['lv']>=1: c[(r['grp'] or '개별',r['lv'])]+=1
    pickle.dump(RV,open('res/review2.pkl','wb')); a=np.array(per)
    print(sorted(c.items())); print('per drawing: strong',a[:,0].mean().round(2),'weak',a[:,1].mean().round(2),'batch-change',a[:,2].mean().round(2),'drawings with batch change',int((a[:,2]>0).sum()))
    ex=collections.Counter((D[r['doc']]['meta']['name'],fam(r['pn']),r['st']) for rs in RV.values() for r in rs if r['grp']=='일괄변경'); print(ex.most_common(12))
