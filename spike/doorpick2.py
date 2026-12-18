import pickle,collections,numpy as np,sys
import doorpick as dp
from doorpick import X,LIB,KEYS,ROT
KEYS2,R=pickle.load(open('res/doorpick.pkl','rb')); assert KEYS2==KEYS
ORA={(o['doc'],o['pi']) for o in pickle.load(open('res/door2.pkl','rb')) if (o['inner_ok']+o['edge_ok'])/o['n']>=0.7}
def same(a,b):
    if a['t']!=b['t'] or abs(a['w']-b['w'])>1 or abs(a['h']-b['h'])>1 or len(a['H'])!=len(b['H']): return False
    d=np.abs(a['H'][:,None,:2]-b['H'][None,:,:2]).max(-1)
    return bool((d.min(1)<=1.5).all() and (d.min(0)<=1.5).all() and (np.abs(a['H'][:,2]-b['H'][d.argmin(1),2])<=0.2).all())
def rect(q,ri,t):
    c=np.array([[0,0],[q['w'],q['h']]],float)@ROT[ri].T+np.array(t); return (*c.min(0),*c.max(0))
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1])); i=ix*iy
    return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
st=collections.Counter(); rows=[]; bytype=collections.defaultdict(collections.Counter)
from door import D
for n,A,parts in X:
    P=[]
    for ki,v,nh,ri,t in R.get(n,[]):
        e=LIB[KEYS[ki]]; P.append(dict(q=e['q'],v=v,nh=nh,r=rect(e['q'],ri,t),nd=len(e['docs']-{n}),ki=ki))
    P.sort(key=lambda p:(-p['v'],-p['v']/p['nh'],-p['nd']))
    top=[]
    for p in P:
        if all(iou(p['r'],q['r'])<0.5 for q in top): top.append(p)
    ty=D[n]['meta'].get('type') if isinstance(D[n].get('meta'),dict) else None
    for q in parts:
        o=(n,q['pi']) in ORA; anyc=any(same(q,p['q']) for p in P); t1=any(same(q,p['q']) for p in top)
        exists=any(n2!=n and any(same(q,q2) for q2 in ps2 if abs(q2['w']-q['w'])<=1 and abs(q2['h']-q['h'])<=1) for n2,_,ps2 in X)
        st['parts']+=1; st['any']+=anyc; st['top']+=t1; st['exists']+=exists
        if o: st['o_parts']+=1; st['o_any']+=anyc; st['o_top']+=t1; st['o_exists']+=exists
        rows.append((n,q['pi'],q['pn'],q['t'],round(float(q['w'])),round(float(q['h'])),len(q['H']),o,exists,anyc,t1))
    st['pred_all']+=len(P); st['pred_top']+=len(top)
    st['top_ok']+=sum(any(same(q,p['q']) for q in parts) for p in top); st['all_ok']+=sum(any(same(q,p['q']) for q in parts) for p in P)
    # size-only correctness of top picks
    st['top_size']+=sum(any(q['t']==p['q']['t'] and abs(q['w']-p['q']['w'])<=1 and abs(q['h']-p['q']['h'])<=1 for q in parts) for p in top)
pickle.dump(rows,open('res/doorpick2.pkl','wb'))
for k in sorted(st): print(k,st[k])
print('precision top',round(100*st['top_ok']/st['pred_top'],1),'size-only',round(100*st['top_size']/st['pred_top'],1),'| recall all big parts',round(100*st['top']/st['parts'],1),'| of parts drawn true in outline: top',round(100*st['o_top']/st['o_parts'],1),'any',round(100*st['o_any']/st['o_parts'],1),'ceiling(exists elsewhere)',round(100*st['o_exists']/st['o_parts'],1))
