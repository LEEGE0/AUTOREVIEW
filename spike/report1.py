# review report for one drawing (cwd = work folder): python3 report1.py <id> <outdir>
import sys,pickle,csv,os,collections,textwrap; sys.path.insert(0,'/tmp/full')
import numpy as np,kfont,id1,id3,gm,dmbox,nnqty,asmbox,asmrel; import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial import cKDTree
from id1 import D,IT,PN,SC,KEY,TYPE
n,O_=sys.argv[1:3]; O_+='/'; os.makedirs(O_,exist_ok=True); BG='#0d1117'; RED='#ff4d4d'; name=D[n]['meta']['name']
R=[r for r in pickle.load(open('res/id2.pkl','rb'))]; Q=[o for o in id3.quantity() if o['doc']==n]
pid=lambda k:'%s %gT %gx%g'%((PN[k] or '품번 없음').replace('KIKI-','KI-'),IT[k][2],round(IT[k][3]['w'],1),round(IT[k][3]['h'],1))
def align(g,b):
    best=None
    for x in (0,1):
        for y in (0,1):
            q=gm.flip(b,x,y); v=sum(gm.frac(q['C'],g['C'],1.))+sum(gm.frac(q['L'],g['L'],1.))
            if best is None or v>best[0]: best=(v,q)
    q=best[1]; A=np.array(g['L'],float).reshape(-1,4); B=np.array(q['L'],float).reshape(-1,4)
    return q,A[cKDTree(B).query(A,p=np.inf)[0]>1],B[cKDTree(A).query(B,p=np.inf)[0]>1]
items=[]
for r in R:
    if not r['lv']: continue
    k=r['k']; g=IT[k][3]; q,u,v=align(g,IT[r['near']][3]); hole=lambda X:len([c for c in X if round(float(c[2]),1) not in (1.5,2.0)]); mk=lambda X:len(X)-hole(X)
    ctr=collections.defaultdict(set); [ctr[(round(float(c[0])),round(float(c[1])))].add(round(float(c[2]),1)) for c in g['C']]
    dbl=[p for p,d in ctr.items() if len(d)>1 and min(d)>5 and any(abs(p[0]-c[0])<1 and abs(p[1]-c[1])<1 for c in r['ot'])]
    tw=[j for j in range(len(IT)) if IT[j][0]==n and j!=k and SC[j]==SC[k] and PN[j]==PN[k] and PN[k]]; tl=min((len(IT[k][3]['L'])-len(IT[j][3]['L']) for j in tw),default=0)
    t=[]; pr=2 if r['lv']==2 else 3
    if dbl: t.append('같은 자리에 지름이 다른 원이 겹쳐 그려짐: %d곳 (지름 %s)'%(len(dbl),' / '.join('%g'%d for d in sorted(ctr[dbl[0]])))); pr=0; ed=sum(min(p[0],p[1],g['w']-p[0],g['h']-p[1])<max(ctr[p])/2 for p in dbl); t+=['그중 %d곳은 부품 외형선에 걸침'%ed] if ed else []
    if tl<-20: t.append('이 도면의 같은 품번 부품 하나와도 다름: 사각 타공 %d개 없음'%round(-tl/4)); pr=0
    if hole(r['ot']) and not dbl: t.append('이 부품에만 있는 원형 타공 %d개'%hole(r['ot']))
    if hole(r['op']): t.append('다른 도면에만 있는 원형 타공 %d개'%hole(r['op']))
    if mk(r['ot']) or mk(r['op']): t.append('절곡 마킹이 다름')
    if (len(u) or len(v)) and tl>=-20: t.append('사각 타공이나 외형선 위치가 다름')
    items.append(dict(pr=pr,kind=r['st'],ks=[k],g=g,q=q,ot=r['ot'],op=r['op'],u=u,v=v,txt=t,cmp='비교: 같은 부품이 있는 다른 도면 %d장'%r['nd']))
for o in Q:
    if o['v'] in('강','약'): ks=[k for k,_ in id3.RAW[n][o['s']]]; items.append(dict(pr=1,kind='수량',ks=ks,g=IT[ks[0]][3],q=None,ot=[],op=[],u=[],v=[],txt=['이 도면 %dEA  /  다른 도면 기준 %dEA'%(o['q'],o['pred'])],cmp='비교: 같은 부품이 있는 다른 도면 %d장'%o['nd'],qv=(o['q'],o['pred'])))
for i,pn,q in dmbox.check(D[n],n):
    for k in [k for k in range(len(IT)) if IT[k][0]==n and IT[k][1]==i]: items.append(dict(pr=0,kind='수량',ks=[k],g=IT[k][3],q=None,ot=[],op=[],u=[],v=[],txt=['이 도면 %dEA  /  조립도에 DM BOX는 1개'%q,'같은 상자에 들어가는 부품들의 수량도 함께 확인'],cmp='비교: 이 도면의 조립도',qv=(q,1)))
REL=asmrel.check(n,D[n]['parts'])
for p,z,mv,ax_ in asmbox.check(n,D[n]['parts'])+REL:     # holes against the plate drawn in the assembly; plates passed as floor/roof are included, doors are not
    for k in [k for k in range(len(IT)) if IT[k][0]==n and D[n]['parts'][IT[k][1]] is p and TYPE[k]!='door']:
        g=IT[k][3]; gc=[c for c in g['C'] if z[1]-1<=c[0]<=z[3]+1 and z[2]-1<=c[1]<=z[4]+1]
        items.append(dict(pr=0,kind='타공 위치',ks=[k],g=g,q=None,ot=gc,op=[],u=[],v=[],txt=['타공 묶음(%d개)의 위치가 조립도와 %s 방향으로 약 %d 다름'%(len(gc),'가로' if ax_==0 else '세로',round(abs(mv)))],cmp='비교: 이 도면의 조립도에 그려진 판 테두리' if not any(p is x[0] and z is x[1] for x in REL) else '비교: 조립도에 그려진 이 부품의 다른 타공'))
NG=nnqty.groups(n); done={k for m in items if m['kind']=='수량' for k in m['ks']}
for c in (NG if len(NG)<=2 else []):    # many runs = a drawing for several sets
    ks=[k for i,_,_ in c for k in range(len(IT)) if IT[k][0]==n and IT[k][1]==i]
    if ks: items.append(dict(pr=1,kind='수량',ks=ks,g=IT[ks[0]][3],q=None,ot=[],op=[],u=[],v=[],txt=['나란히 있는 부품 %d개의 수량이 비슷한 부품들과 다름'%len(c)]+['%gT %gx%g: 이 도면 %dEA / 비슷한 부품 기준 %dEA'%(IT[k][2],round(IT[k][3]['w'],1),round(IT[k][3]['h'],1),q,b) for k,(_,q,b) in zip(ks,c)],cmp='비교: 다른 도면의 비슷한 부품 (신경망)',qv=(c[0][1],c[0][2])))
items.sort(key=lambda m:(m['pr'],-IT[m['ks'][0]][3]['w']))
bbs={k:D[n]['parts'][IT[k][1]]['bb'] for k in range(len(IT)) if IT[k][0]==n and max(IT[k][3]['w'],IT[k][3]['h'])<=3500 and not (PN[k] or '').startswith('RAL')}
P=pickle.load(open('/tmp/full/prim/%s.pkl'%n,'rb')); L=np.array([p[1:5] for p in P if p[0]=='L']); C=np.array([p[1:4] for p in P if p[0]=='C'])
fx=min(bbs[k][0] for it in items for k in it['ks'])-600; V=np.array([b for b in bbs.values() if b[0]>=fx]); x0,x1=fx,V[:,2].max()+1400; y0,y1=V[:,1].min()-300,V[:,3].max()+500; nb=max(1,round(((y1-y0)/(x1-x0)*1.45)**.5)); H=(y1-y0)/nb
pages=[]
f,axs=plt.subplots(1,nb,figsize=(22,15.5),facecolor=BG); axs=np.atleast_1d(axs)
for b,ax in enumerate(axs):
    hi=y1-b*H; lo=hi-H; ax.set_facecolor(BG); ax.axis('off'); m=(np.minimum(L[:,1],L[:,3])>lo-3000)&(np.maximum(L[:,1],L[:,3])<hi+3000)&(np.minimum(L[:,0],L[:,2])>x0)&(np.maximum(L[:,0],L[:,2])<x1)
    ax.add_collection(LineCollection(L[m].reshape(-1,2,2),colors='#7d8896',linewidths=.35)); ax.set_xlim(x0,x1); ax.set_ylim(lo,hi); ax.set_aspect('equal'); ax.set_title('%s'%('%d번째 칸'%(b+1)),color='#c9d1d9',fontsize=12)
    for i,it in enumerate(items,1):
        for k in it['ks']:
            q=bbs[k]
            if lo<=(q[1]+q[3])/2<hi: ax.add_patch(plt.Rectangle((q[0]-60,q[1]-60),q[2]-q[0]+120,q[3]-q[1]+120,fill=False,ec=RED,lw=1.8)); ax.text(q[2]+110,(q[1]+q[3])/2,str(i),color='#ffd166',fontsize=17,weight='bold',va='center')
f.suptitle('%s   검도 표시 위치 (오른쪽 부품 전개도 영역을 위에서부터 %d칸으로 나눔)'%(name,nb),color='w',fontsize=17,y=.985); f.subplots_adjust(left=.01,right=.99,top=.94,bottom=.01,wspace=.02); pages.append(f)
def one(ax,i,it):
    ax.set_facecolor(BG); ax.axis('off'); g,q=it['g'],it['q']; s=max(g['w'],g['h'])*.011; up=(g['h']+max(60,.12*g['h'])) if q else 0
    def dr(g,dy,col,M,X,lab):
        ax.add_collection(LineCollection([[(a,b+dy),(c,d+dy)] for a,b,c,d in g['L']],colors=col,linewidths=.9))
        for x,y,d in g['C']: ax.add_patch(plt.Circle((x,y+dy),d/2,fill=False,color=col,lw=.9))
        for x,y,d in M: ax.add_patch(plt.Circle((x,y+dy),d/2+s,fill=False,color=RED,lw=1.6))
        if len(X): ax.add_collection(LineCollection([[(a,b+dy),(c,d+dy)] for a,b,c,d in X],colors=RED,linewidths=2.2))
        ax.text(-.012*g['w'],dy+g['h']/2,lab,color=col,fontsize=10,ha='right',va='center')
    dr(g,up,'#f0f4f8',it['ot'],it['u'],'이 도면')
    if q: dr(q,0,'#8592a0',it['op'],it['v'],'다른\n도면')
    ax.set_xlim(-.13*g['w'],1.02*g['w']); ax.set_ylim(-.02*g['h']-10,up+g['h']+10); ax.set_aspect('equal')
    ax.set_title('%d  [%s] %s'%(i,it['kind'],pid(it['ks'][0])),color='#ffd166',fontsize=15,loc='left'); ax.text(0,-.03,'\n'.join(it['txt']+[it['cmp']]),transform=ax.transAxes,color='#ff8a8a',fontsize=12,va='top')
def page(sub,title,cols=2):
    rows=-(-len(sub)//cols); f,axs=plt.subplots(rows,cols,figsize=(20,4.9*rows+(2.4 if rows>1 else 3.2)),facecolor=BG); axs=np.atleast_1d(axs).ravel()
    for ax in axs: ax.axis('off')
    for ax,(i,it) in zip(axs,sub): one(ax,i,it)
    f.suptitle(title,color='w',fontsize=17); f.text(.01,.006,'빨간색: 서로 다른 곳   흰색: 이 도면의 부품   회색: 다른 도면의 가장 비슷한 같은 부품',color='#c9d1d9',fontsize=11); f.subplots_adjust(left=.03,right=.98,top=1-1.0/(4.9*rows+(2.4 if rows>1 else 3.2)),bottom=(2.3 if rows>1 else 2.6)/(4.9*rows+(2.4 if rows>1 else 3.2)),hspace=.5,wspace=.08); return f
E=list(enumerate(items,1)); A=[e for e in E if e[1]['pr']<=1]; B=[e for e in E if e[1]['pr']>1]
pages.append(page(A,'먼저 볼 곳  (%s)'%name))
for a in range(0,len(B),6): pages.append(page(B[a:a+6],'다른 도면과 다른 곳: 이 공정에 맞춘 변경이면 정상  (%s)'%name))
with PdfPages(O_+'검도결과.pdf') as pdf:
    for f in pages: pdf.savefig(f,facecolor=BG,dpi=110)
pages[0].savefig(O_+'1_표시위치.png',dpi=95,facecolor=BG); pages[1].savefig(O_+'2_먼저볼곳.png',dpi=95,facecolor=BG); 
for i,f in enumerate(pages[2:]): f.savefig('/tmp/rp%d.png'%i,dpi=70,facecolor=BG)
with open(O_+'검도목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['번호','구분','부품','내용','비교 근거'])
    for i,it in E: w.writerow([i,'먼저 볼 곳' if it['pr']<=1 else '다른 도면과 다름',pid(it['ks'][0]),' / '.join(it['txt']),it['cmp']])
    for r in R:
        if r['st']=='근거부족' and not (PN[r['k']] or '').startswith('RAL'): w.writerow(['','판정 안 함',pid(r['k']),'타공·외형 비교할 같은 부품이 부족함','같은 크기 부품이 있는 다른 도면 %d장'%r['nd']])
    for p in D[n]['parts']:
        if not p.get('L'): w.writerow(['','판정 안 함',p['txt'].strip(' /'),'라벨에 연결된 전개도를 찾지 못함',''])
    for k,b in bbs.items():
        if TYPE[k]: w.writerow(['','제외',pid(k),'도어' if TYPE[k]=='door' else '바닥판·천장판류',''])
print(len(items),[(i,it['pr'],it['kind'],pid(it['ks'][0]),it['txt']) for i,it in E]); print('비교',sum(r['st']!='근거부족' for r in R),'부족',sum(r['st']=='근거부족' for r in R),'qty',collections.Counter(o['v'] for o in Q))
