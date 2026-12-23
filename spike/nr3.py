import pickle,collections,numpy as np,sys,os,csv,random,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'); plt.rcParams['font.family']='NanumGothic'
sys.path.insert(0,'/tmp/full'); import nr1,review,gm
D=nr1.D; R=pickle.load(open('res/nr2.pkl','rb')); out=sys.argv[1]; os.makedirs(out,exist_ok=True); BG='#0d1117'
def draw(ax,g,col,lw):
    for x1,y1,x2,y2 in g['L']: ax.plot([x1,x2],[y1,y2],color=col,lw=lw)
    for x,y,d in g['C']: ax.add_patch(plt.Circle((x,y),d/2,fill=False,color=col,lw=lw))
# pick strong flags, one per drawing, 타공 first then 외형
idx=[i for i,r in enumerate(R) if r['lv']==2]
idx.sort(key=lambda i:(R[i]['st']!='타공',-R[i]['ndoc']))
pick=[]; seen=set()
import re
def ndiff(r):
    m=re.search(r'다른 원 (\d+)개',r['why']); return int(m.group(1)) if m else 0
for i in idx:
    w,h=R[i]['w'],R[i]['h']
    if R[i]['doc'] in seen or max(w,h)/min(w,h)>4 or (R[i]['st']=='타공' and ndiff(R[i])>20): continue
    seen.add(R[i]['doc']); pick.append(i)
    if len(pick)==8: break
rows=[]
for im in range(2):
    fig,axs=plt.subplots(2,2,figsize=(18,16),facecolor=BG); axs=axs.ravel()
    for j,ax in enumerate(axs):
        ax.set_facecolor(BG); ax.axis('off')
        if im*4+j>=len(pick): continue
        i=pick[im*4+j]; n,pi,t,g=nr1.IT[i]; r=review.check(g,nr1.others(i)[:200]); lab='%d-%d'%(13+im,j+1)
        pat=r['pat']; best=None
        for fx in (0,1):
            for fy in (0,1):
                q=gm.flip(pat,fx,fy); a,b,ot,op,lf=review.diff(q,g)
                if best is None or a+b<best[0]: best=(a+b,q,ot,op)
        _,q,ot,op=best
        draw(ax,q,'#8b949e',0.8); draw(ax,g,'#58a6ff',1.0)
        for x,y,d in ot: ax.add_patch(plt.Circle((x,y),max(d,6)*1.8,fill=False,color='#ff4d4d',lw=2))
        for x,y,d in op: ax.add_patch(plt.Circle((x,y),max(d,6)*1.8,fill=False,color='#ff9f1c',lw=2,ls='--'))
        ax.set_xlim(-30,g['w']+30); ax.set_ylim(-30,g['h']+30); ax.set_aspect('equal')
        ax.set_title('%s\n%s  품번 없음 %gx%g %sT\n%s'%(lab,D[n]['meta']['name'][:28],round(g['w'],1),round(g['h'],1),t,r['why'][:70]),color='w',fontsize=10)
        rows.append((lab,D[n]['meta']['name'],round(g['w'],1),round(g['h'],1),t,r['st'],r['why'],R[i]['ndoc']))
    fig.suptitle('확인 %d  품번 없는 부품: 다른 도면의 같은 크기 부품과 타공이 다름 (번호별로 판정)'%(13+im),color='w',fontsize=14)
    fig.text(0.01,0.01,'파란선: 이 도면의 부품   회색선: 다른 도면의 같은 크기 부품(가장 가까운 것)   빨간 원: 이 부품에만 있는 타공   주황 점선 원: 다른 도면에만 있는 타공',color='#c9d1d9',fontsize=9)
    fig.savefig('%s/확인_%d_품번없는부품.png'%(out,13+im),dpi=100,facecolor=BG,bbox_inches='tight'); plt.close(fig)
with open(out+'/확인_13_14_번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['번호','도면','가로','세로','두께','판정','이유','같은 크기가 있던 다른 도면 수']); w.writerows(rows)
allr=[(D[r['doc']]['meta']['name'],round(r['w'],1),round(r['h'],1),r['t'],r['st'],'강' if r['lv']==2 else '약',r['why']) for r in R if r['lv']>=1]
with open(out+'/품번없는부품_표시목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','가로','세로','두께','판정','강약','이유']); w.writerows(sorted(allr))
def typ(n):
    t=D[n]['meta']['typ']; return 'PKI/옥내' if t in('PKI','옥내') else t
S=[]
for g in ('PKO','옥외','PKI/옥내','전체'):
    B=[r for r in R if g=='전체' or typ(r['doc'])==g]; nd=len({r['doc'] for r in B}); c=collections.Counter((r['st'],r['lv']) for r in B)
    S.append((g,len(B),c[('정상',0)],c[('근거부족',0)],c[('타공',2)]+c[('외형',2)],c[('타공',1)]+c[('외형',1)],round((c[('타공',2)]+c[('외형',2)])/nd,2),round((c[('타공',1)]+c[('외형',1)])/nd,2)))
with open(out+'/요약표.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['구분','품번 없는 부품(도어 제외)','정상','근거부족(같은 크기가 다른 도면 3개 미만)','강 표시','약 표시','도면당 강','도면당 약']); w.writerows(S)
print(S); print(rows)
