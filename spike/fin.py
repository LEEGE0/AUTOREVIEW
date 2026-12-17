import pickle,collections,csv,sys,random
sys.path.insert(0,'/tmp/full'); import an4
from an4 import *
O='/tmp/full/res2/'; import os; os.makedirs(O,exist_ok=True)
def rt(r):
    if r is None: return ''
    if r[0]=='const': return '고정 %g'%r[1]
    if r[0]=='suf': return '품번숫자x%g%+g'%(r[1][0],r[1][1])
    return '조립도치수%+g'%r[1][0]
# rule table (all data)
w=csv.writer(open(O+'품번별_치수규칙_v2.csv','w',newline='',encoding='utf-8-sig'))
w.writerow(['품번','등장 도면수','등장 횟수','긴변 규칙','긴변 일치율','짧은변 규칙','짧은변 일치율','판정','가장 흔한 치수(긴변x짧은변:횟수)'])
vc=collections.Counter()
for pn,v in sorted(occ.items(),key=lambda x:-len(x[1])):
    rl=pick(rules_for(pn,1,None)); rw=pick(rules_for(pn,2,None))
    if rl is None or rw is None: ver='근거 부족'
    else: ver={'G':'자동 생성 가능','W':'규칙 유력','R':'규칙 불충분'}[verdict(rl,rw)]
    vc[ver]+=1
    top=collections.Counter((o[1],o[2]) for o in v).most_common(3)
    w.writerow([pn,ndocs[pn],len(v),rt(rl),round(rl[2],3) if rl else '',rt(rw),round(rw[2],3) if rw else '',ver,' / '.join('%gx%g:%d'%(a[0],a[1],c) for a,c in top)])
print(vc)
w=csv.writer(open(O+'전체_부품전개도_목록_v2.csv','w',newline='',encoding='utf-8-sig'))
w.writerow(['월','거래처폴더','도면','타입','품번','두께','수량','전개 긴변','전개 짧은변','구멍수','원문 표기'])
for n,d in DOCS.items():
    m=d['meta']
    for p in d['parts']:
        if p['L']: w.writerow([m['month'],m['grp'],m['name'],m['typ'],p['pn'] or '',p['t'],p['q'] or '',p['L'],p['W'],p['nh'],p['txt'][:80]])
# hold-out sheet data for same job as before
H=random.Random(20261217).choice(sorted(DOCS)); hd=DOCS[H]; print(hd['meta']['name'])
out=[];seen=set()
for p in hd['parts']:
    if not p['L'] or p['L']>3500: continue
    k=(p['pn'],p['L'],p['W'],p['t'])
    if k in seen: continue
    seen.add(k); pn=p['pn']
    if not pn: out.append(dict(p=p,verdict='R',why='품번 없음',pl=None,pw=None)); continue
    rl=pick(rules_for(pn,1,H)); rw=pick(rules_for(pn,2,H))
    if rl is None or rw is None: out.append(dict(p=p,verdict='R',why='과거 자료 부족',pl=None,pw=None)); continue
    out.append(dict(p=p,verdict=verdict(rl,rw),why='과거 %d회, 일치율 %d%%'%(min(rl[3],rw[3]),round(min(rl[2],rw[2])*100)),pl=predict(rl,H),pw=predict(rw,H),rl=rt(rl),rw=rt(rw)))
for o in out: o['hit']=None if o['pl'] is None or o['pw'] is None else (abs(o['pl']-o['p']['L'])<=0.5 and abs(o['pw']-o['p']['W'])<=0.5)
print(collections.Counter((o['verdict'],o['hit']) for o in out),len(out))
pickle.dump((H,hd['meta'],out,20261217),open('/tmp/full/res/hold.pkl','wb'))
