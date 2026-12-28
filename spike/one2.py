# check one drawing against all others (cwd = work folder made by one.py): python3 one2.py <id>
import sys,pickle,io,contextlib,collections,re
sys.path.insert(0,'/tmp/full'); n=sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    import doorlib,numpy as np
D_=pickle.load(open('res/docs3.pkl','rb')); doorlib.D=D_; doorlib.door.D=D_; doorlib.door.src.D=D_
src=open('/tmp/full/dcls.py').read(); ns={'np':np}; exec(src[src.index('def feat(q)'):src.index('NAMES=')],ns)
Md,_=pickle.load(open('res/dcls.pkl','rb')); _,_,ps=doorlib.build(n)
rows=[r for r in pickle.load(open('/tmp/full/res/dcls_all.pkl','rb')) if r[0]!=n]+[(n,q['pi'],q['pn'],q['t'],round(float(q['w'])),round(float(q['h'])),len(q['H']),float(Md.predict_proba([ns['feat'](q)])[0,1])) for q in ps]
pickle.dump(rows,open('res/dcls_all.pkl','wb'))
import id1,id2,id3
R=[id2.check(k) for k in range(len(id1.IT)) if id1.IT[k][0]==n and id1.TYPE[k] is None]; pickle.dump(R,open('res/id2.pkl','wb'))
O=[o for o in id3.quantity() if o['doc']==n]; a=id3.docs.index(n); M=id3.missing(a); X=[x for x in id3.mismatch() if id1.IT[x[0]][0]==n]; pickle.dump((O,M,X),open('res/id3.pkl','wb'))
K=[k for k in range(len(id1.IT)) if id1.IT[k][0]==n]; pid=lambda k:(id1.PN[k],id1.IT[k][2],id1.IT[k][3]['w'],id1.IT[k][3]['h'])
print('parts',len(K),collections.Counter(id1.TYPE[k] for k in K)); print('shape',collections.Counter((r['st'],r['lv']) for r in R)); print('qty',collections.Counter(o['v'] for o in O),'kinds',len([s for s in id3.RAW[n] if not id3.passed(n,s)]))
for r in R:
    if r['lv']: print(' ',r['st'],r['lv'],pid(r['k']),r['why'],'top',r['np'])
for o in O:
    if o['v']!='정상': print('  Q',o['v'],o['s'],[id1.PN[k] for k,_ in id3.RAW[n][o['s']]],[q for _,q in id3.RAW[n][o['s']]],o['pred'],round(o['share'],2),o['n'])
print('missing',M); print('mismatch',[(pid(x[0]),x[1:]) for x in X])
print('unlinked',[(p['txt']) for p in id1.D[n]['parts'] if not p.get('L')])
print('근거부족',[(pid(r['k']),r['nd'],r['why'][-12:]) for r in R if r['st']=='근거부족'])
print('EA all',collections.Counter(q for s,v in id3.RAW[n].items() for _,q in v))
