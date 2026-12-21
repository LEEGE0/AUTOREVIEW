import pickle,collections,csv,os,io,contextlib
from door import D
AL=pickle.load(open('res/alone.pkl','rb'))
door7={2,3,4,5,6,7,8,9,10}; gen7={1,11,12,13,14,15,16,17,18,19,20,22,23}
def base(p):
    pn=p['pn']; t=p['t']; w=round(max(p['w'],p['h'])); h=round(min(p['w'],p['h']))
    if pn: return '도어' if pn.startswith('KI-54E') else '일반부품'
    if t>=2.3: return '도어' if (t>=3 and w==2347) else '일반부품'
    if h==690: return '도어'
    if (w,h) in {(1561,967),(1561,1069),(1564,956),(2364,957),(518,518),(780,254)}: return '일반부품'
    return None
U={}
for ring,n,p,s in AL:
    if base(p) is None: U.setdefault(p['ki'],p)
items=sorted(U.items(),key=lambda x:(-max(x[1]['w'],x[1]['h']),-min(x[1]['w'],x[1]['h'])))
lab7={ki:('도어' if j in door7 else '일반부품' if j in gen7 else '미정') for j,(ki,p) in enumerate(items,1)}
print([(j,round(p['w']),round(p['h'])) for j,(ki,p) in enumerate(items,1)])
rows=[]; c=collections.Counter(); okc=collections.Counter(); docs=collections.defaultdict(set)
for ring,n,p,s in AL:
    k=base(p) or lab7[p['ki']]; c[k]+=1; okc[k]+=p['ok']; docs[k].add(n)
    rows.append((D[n]['meta']['name'],p['pn'] or '(품번 없음)',p['t'],round(p['w']),round(p['h']),k,'O' if p['ok'] else 'X',round(s,2)))
print(c,okc,{k:len(v) for k,v in docs.items()})
pickle.dump({(r[0],r[1],r[2],r[3],r[4]):r[5] for r in rows},open('res/doorlabel.pkl','wb'))
OUT='/mnt/project-files/도어_일반부품_판정반영_v15/'; os.makedirs(OUT,exist_ok=True)
with open(OUT+'판정반영_전체목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','품번','두께','가로','세로','판정','실제 부품과 일치','신뢰점수']); w.writerows(sorted(rows))
