# v26: one list per drawing (shape + quantity + missing), doors and 바닥판/천장판 passed. Images 16 (quantity) and 17 (which 품번 are 바닥판/천장판)
import pickle,collections,csv,sys,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import dv7,qt1,qt2,review2
D=qt1.D; docs=qt1.docs; IDS=qt1.IDS; BG='#0d1117'; O_=sys.argv[1]+'/'; os.makedirs(O_,exist_ok=True)
G=pickle.load(open('res/geo.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb')); O=pickle.load(open('res/qt2.pkl','rb')); M=pickle.load(open('res/qt2m.pkl','rb'))
nm=lambda n:D[n]['meta']['name']; idn=lambda k:k[1] if k[0]=='P' else '품번 없음 %gT %gx%g'%k[1:]
bn=lambda b:'도면마다 고정' if b==len(IDS) else '면수' if b==len(IDS)+1 else idn(IDS[b])
occ=pickle.load(open('res/gocc.pkl','rb')); PIS=collections.defaultdict(list)   # part index of each review row (same order as review.review_doc)
for pn,v in occ.items():
    for m,g in v: PIS[m].append((pn,g['pi']))
rows=[]; passed=collections.Counter()
for n,rs in pickle.load(open('res/review2.pkl','rb')).items():
    assert [r['pn'] for r in rs]==[a for a,_ in PIS[n]]
    for r,(_,pi) in zip(rs,PIS[n]):
        if qt1.isdoor(n,pi,D[n]['parts'][pi]): passed['도어(품번 있음)']+=1; continue
        if r['lv'] and not r['grp']: rows.append((nm(n),'타공' if r['st']=='타공' else '외형','강' if r['lv']==2 else '약',r['pn'],'','',r['why'],n))
for r in pickle.load(open('res/nr2.pkl','rb')):
    p=D[r['doc']]['parts'][r['pi']]
    if qt1.plate(p): passed['바닥판·천장판류(품번 없음)']+=1; continue
    if r['lv']: rows.append((nm(r['doc']),r['st'],'강' if r['lv']==2 else '약',idn(('U',p['t'],round(p['L'],1),round(p['W'],1))),'','',r['why'],r['doc']))
passed['도어(품번 없음)']=sum(1 for n,i in qt1.DOOR if not D[n]['parts'][i].get('pn'))
def why(o): x=max(o['why'],key=lambda x:(x[3]<len(IDS),x[2])); return '다른 도면 %d장에서 %s의 %g배'%(x[2],bn(x[3]),x[4]) if x[3]<len(IDS) else '다른 도면 %d장에서 도면마다 %g개'%(x[2],x[4])
for o in O:
    if o['v'] in('강','약'): rows.append((nm(o['doc']),'수량',o['v'],idn(o['k']),int(o['q']),int(o['pred']),why(o),o['doc']))
miss=[]
for a,j,v in M:
    if v[1]>=.5 and not any(k==IDS[j] for k in qt1.RAW[docs[a]]): miss.append((docs[a],IDS[j],v)); rows.append((nm(docs[a]),'빠짐',"약",idn(IDS[j]),0,'',"함께 쓰이는 부품 %d종이 있는데 이 부품만 없음"%v[0],docs[a]))
rows.sort(key=lambda r:(r[0],r[2]!='강',r[1]))
with open(O_+'도면별_표시목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','검사','강약','부품','이 도면 수량','다른 도면 기준 수량','이유']); w.writerows(r[:7] for r in rows)
c=collections.Counter((r[1],r[2]) for r in rows); print(c,dict(passed)); per=collections.Counter(r[7] for r in rows if r[2]=='강'); print('강',sum(per.values()),'per drawing %.2f'%(sum(per.values())/len(docs)),'none',len(docs)-len(per),'약 %.2f'%(sum(r[2]=='약' for r in rows)/len(docs)))
def draw(ax,g):
    for x1,y1,x2,y2 in g['L']: ax.plot([x1,x2],[y1,y2],color='#58a6ff',lw=1)
    for x,y,d in g['C']: ax.add_patch(plt.Circle((x,y),d/2,fill=False,color='#58a6ff',lw=1))
    m=.03*g['w']+5; ax.set_xlim(-m,g['w']+m); ax.set_ylim(-m,g['h']+m); ax.set_aspect('equal'); ax.axis('off')
def geom(n,k):
    for i,q in qt1.RAW[n][k]:
        g=G[n][i] or G0[n][i]
        if g: return g
def fig(no,title,cards,cols,foot):
    r=-(-len(cards)//cols); f,axs=plt.subplots(r,cols,figsize=(5.6*cols,3.9*r),facecolor=BG); axs=np.atleast_1d(axs).ravel()
    for ax in axs: ax.axis('off')
    for i,(ax,(g,t,s)) in enumerate(zip(axs,cards)):
        if g: draw(ax,g)
        ax.set_title('%d-%d'%(no,i+1),color='#ff9f1c',fontsize=17,weight='bold',loc='left'); ax.text(.5,-.04,t,transform=ax.transAxes,color='w',fontsize=11,ha='center',va='top'); ax.text(.5,-.04,'\n'*(t.count('\n')+1)+s,transform=ax.transAxes,color='#ff6b6b',fontsize=12,ha='center',va='top')
    f.suptitle('확인 %d  %s'%(no,title),color='w',fontsize=16,y=.99); f.text(.01,.004,foot,color='#c9d1d9',fontsize=10); f.subplots_adjust(hspace=.75,wspace=.15,top=.91,bottom=.11,left=.03,right=.97); f.savefig(O_+'확인_%d.png'%no,dpi=100,facecolor=BG); plt.close(f)
pick=[('0916-K&J-PKO-2',('U',3.2,1593,280)),('1023-이룸PKO-2',('P','KI-54F 16D')),('0810-효성-PKO-2',('P','KI-29D-16')),('1202-예스PKO-2',('P','KIKI-14D-24 3')),('1127-태우',('P','KI-12A-107')),('1106-길상-PKO-3',('U',3.2,720,65)),('0911-SY(한우리)옥외',('U',3.2,1326,112)),('0702-해성',('P','KI-26F-16'))]
cards=[]
for s,k in pick:
    o=next(o for o in O if o['k']==k and nm(o['doc']).startswith(s) and o['v']=='강'); lab=[q for i,q in qt1.RAW[o['doc']][k]]
    cards.append((geom(o['doc'],k),'%s\n%s'%(nm(o['doc'])[:30],idn(k).replace('KIKI-','KI-')),'이 도면 %dEA%s  /  다른 도면 기준 %dEA\n%s'%(o['q'],' (라벨 '+'+'.join(map(str,lab))+')' if len(lab)>1 else '',o['pred'],why(o).replace('KIKI-','KI-'))))
n,k,v=next(m for m in miss if m[1][1]=='KI-13K' and '유현' in nm(m[0])); g=next(geom(m,k) for m in docs if k in qt1.RAW[m] and geom(m,k)); cards.append((g,'%s\nKI-13K'%nm(n)[:30],'이 도면에 없음\n함께 쓰이는 부품 %d종은 모두 있음'%v[0]))
fig(16,'수량이 다른 도면과 다른 부품',cards,3,'파란선: 부품 전개도   빨간 글씨: 다른 점')
fl=collections.Counter(); ex=collections.defaultdict(collections.Counter)
for r in rows:
    if r[1] in('타공','외형') and not r[3].startswith('품번'): fl['-'.join(r[3].split('-')[:2])[:6]]+=1
for n in docs:
    for i,p in enumerate(D[n]['parts']):
        if p.get('pn') and p.get('L') and G[n][i] and not qt1.isdoor(n,i,p): ex[p['pn'][:6]][(p['pn'],round(p['L']),round(p['W']))]+=1
big=[f for f in ex if sum(c for (a,l,w),c in ex[f].items() if w>=290 and l/w<=4)>=.7*sum(ex[f].values()) and fl[f]>=10]; big.sort(key=lambda f:-fl[f]); print([(f,fl[f],sum(ex[f].values())) for f in big])
cards=[]
for f in big[:12]:
    (pn,l,w),_=ex[f].most_common(1)[0]; g=next(G[n][i] for n in docs for i,p in enumerate(D[n]['parts']) if p.get('pn')==pn and p.get('L') and G[n][i] and round(p['L'])==l and round(p['W'])==w); cards.append((g,'%s (예: %s)'%(f,pn),'%d x %d'%(l,w)))
fig(17,'이 중 바닥판·천장판인 번호는?',cards,4,'품번 있는 넓은 판 가운데 다름 표시가 많은 품번군의 대표 부품')
