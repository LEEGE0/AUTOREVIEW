import pickle,collections,csv,sys
sys.path.insert(0,'/tmp/full')
import importlib.util
DOCS=pickle.load(open('/tmp/full/res/docs.pkl','rb'))
occ,rules,stable,varied=pickle.load(open('/tmp/full/res/rules.pkl','rb'))
def ok(rule,n,v):
    if rule[0]=='const': return abs(v-rule[1])<=0.5
    return any(abs(v-rule[1]-e)<=0.15 for e in DOCS[n]['adims'])
def desc(r,dim):
    if r[0]=='const': return '%s = %.1f 고정'%(dim,r[1])
    return '%s = 조립도 치수 %s %.1f'%(dim,'+' if r[1]>=0 else '-',abs(r[1])) if r[1] else '%s = 조립도 치수 그대로'%dim
O='/tmp/full/res/'
rel=[];sus=[]
w=csv.writer(open(O+'품번별_치수규칙.csv','w',newline='',encoding='utf-8-sig'))
w.writerow(['품번','등장 도면수','등장 횟수','긴변 규칙','긴변 일치율','짧은변 규칙','짧은변 일치율','둘다 일치율','판정','가장 흔한 치수(긴변x짧은변:횟수)'])
for pn,(rl,rw) in sorted(rules.items(),key=lambda x:-len(occ[x[0]])):
    v=occ[pn]; a=[ok(rl,o[0],o[1]) for o in v]; b=[ok(rw,o[0],o[2]) for o in v]; both=sum(x and y for x,y in zip(a,b))/len(v)
    verdict='자동 생성 가능' if both>=0.95 else '규칙 유력(예외 확인 필요)' if both>=0.8 else '규칙 불충분'
    rel.append((pn,len(v),both,verdict))
    top=collections.Counter((o[1],o[2]) for o in v).most_common(3)
    w.writerow([pn,len(set(o[0] for o in v)),len(v),desc(rl,'긴변'),round(sum(a)/len(a),3),desc(rw,'짧은변'),round(sum(b)/len(b),3),round(both,3),verdict,' / '.join('%gx%g:%d'%(x[0],x[1],c) for x,c in top)])
    if both>=0.8:
        for o,x,y in zip(v,a,b):
            if not (x and y): sus.append((DOCS[o[0]]['meta']['month'],DOCS[o[0]]['meta']['name'],pn,o[1],o[2],o[3],desc(rl,'긴변'),desc(rw,'짧은변'),'긴변' if not x else '', '짧은변' if not y else ''))
c=collections.Counter(r[3] for r in rel); print(c)
oc=collections.Counter(); 
for r in rel: oc[r[3]]+=r[1]
print(oc, sum(oc.values()))
w=csv.writer(open(O+'규칙과_어긋나는_부품_의심목록.csv','w',newline='',encoding='utf-8-sig'))
w.writerow(['월','도면','품번','긴변','짧은변','두께','긴변 규칙','짧은변 규칙','어긋난 곳','어긋난 곳2'])
for s in sorted(sus): w.writerow(s)
print('suspects',len(sus),'in docs',len(set(s[1] for s in sus)))
w=csv.writer(open(O+'전체_부품전개도_목록.csv','w',newline='',encoding='utf-8-sig'))
w.writerow(['월','거래처폴더','도면','타입','품번','두께','수량','전개 긴변','전개 짧은변','구멍수','원문 표기'])
for n,d in DOCS.items():
    m=d['meta']
    for p in d['parts']:
        if p['L']: w.writerow([m['month'],m['grp'],m['name'],m['typ'],p['pn'] or '',p['t'],p['q'] or '',p['L'],p['W'],p['nh'],p['txt'][:80]])
w=csv.writer(open(O+'도면_목록.csv','w',newline='',encoding='utf-8-sig'))
w.writerow(['월','거래처폴더','도면','거래처','타입','면수','부품 표기수','형상 연결된 부품수','품번 있는 부품수','조립도 치수 후보수'])
for n,d in sorted(DOCS.items(),key=lambda x:(x[1]['meta']['month'],x[1]['meta']['name'])):
    m=d['meta']; P=d['parts']
    w.writerow([m['month'],m['grp'],m['name'],m['cust'],m['typ'],m['faces'] or '',len(P),sum(1 for p in P if p['L']),sum(1 for p in P if p['L'] and p['pn']),len(d['adims'])])
# by type LOO-like accuracy using full rules
bt=collections.defaultdict(lambda:[0,0])
for pn,(rl,rw) in rules.items():
    for o in occ[pn]:
        t=DOCS[o[0]]['meta']['typ']; bt[t][0]+=ok(rl,o[0],o[1]) and ok(rw,o[0],o[2]); bt[t][1]+=1
print({k:(v[0],v[1],round(v[0]/v[1],2)) for k,v in bt.items()})
nolab=sum(1 for d in DOCS.values() for p in d['parts'] if p['L'] and not p['pn']); print('no pn',nolab)
