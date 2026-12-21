import pickle,collections,numpy as np,sys,os,csv,random
sys.path.insert(0,'/tmp/full'); import review
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name(); plt.rcParams['axes.unicode_minus']=False
D=pickle.load(open('res/docs3.pkl','rb')); RV=pickle.load(open('res/review.pkl','rb')); OUT='/mnt/project-files/검도_1차_v18/'
S=[r for rs in RV.values() for r in rs if r['lv']==2]
random.seed(3)
def pick(st,k,maxw=3300):
    c=[r for r in S if r['st']==st and r['g']['w']<=maxw and r['g']['h']>=60]; c.sort(key=lambda r:-r.get('M',r['N'])); seen=set(); out=[]
    for r in c:
        if r['pn'] in seen: continue
        seen.add(r['pn']); out.append(r)
        if len(out)==k: break
    return out
rows=[]
def draw(fl,title,tag,fig_no):
    x=0;y=0;rowh=0;W=7000;pos=[]
    for r in fl:
        g=r['g']
        if x+g['w']>W and x>0: x=0;y-=rowh+1100;rowh=0
        pos.append((x,y-g['h'],r)); x+=max(g['w'],2200)+600; rowh=max(rowh,g['h'])
    ymin=min(p[1] for p in pos)-900
    fig,ax=plt.subplots(figsize=(22,max(6,22*(-ymin+1300)/(W+200))),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
    for j,(X,Y,r) in enumerate(pos,1):
        g=r['g']; col='#ff5050'
        if g['L']: ax.add_collection(LineCollection([[(X+a,Y+b),(X+c_,Y+d)] for a,b,c_,d in g['L']],colors='#7f8894',linewidths=0.6))
        for a,b,d in g['C']: ax.add_patch(plt.Circle((X+a,Y+b),max(d/2,4),fill=False,color='#c8d0d8',lw=0.7))
        for a,b,d in r.get('only_this',[]): ax.add_patch(plt.Circle((X+a,Y+b),max(d/2,4)+14,fill=False,color='#ff5050',lw=1.8))
        for a,b,d in r.get('only_past',[]): ax.add_patch(plt.Circle((X+a,Y+b),max(d/2,4)+14,fill=False,color='#40a0ff',lw=1.8,ls='--'))
        ax.text(X,Y+g['h']+60,'%d-%d'%(fig_no,j),color='white',fontsize=18,va='bottom')
        ax.text(X,Y-100,'[%s] %s  %gx%g'%(r['st'],r['pn'],round(g['w'],1),round(g['h'],1)),color=col,fontsize=11,va='top'); ax.text(X,Y-280,D[r['doc']]['meta']['name'][:34],color='#c8d0d8',fontsize=8.5,va='top')
        why=r['why']
        for li,s in enumerate([why[i:i+40] for i in range(0,len(why),40)][:3]): ax.text(X,Y-450-170*li,s,color=col,fontsize=8.5,va='top')
        rows.append(('%d-%d'%(fig_no,j),D[r['doc']]['meta']['name'],r['pn'],round(g['w'],1),round(g['h'],1),r['st'],r['why']))
    ax.set_xlim(-100,W+100); ax.set_ylim(ymin,1300); ax.text(0,1100,'그림 %d  %s'%(fig_no,title),color='white',fontsize=13)
    fig.savefig(OUT+tag,dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)
draw(pick('타공',6),'타공이 과거 도면과 다르다고 강하게 표시된 부품 (빨간 원 = 이 도면에만 있음, 파란 점선 원 = 과거에는 있는데 이 도면에 없음)','확인_3_타공.png',3)
draw(pick('치수',6),'크기가 과거 도면에 없던 값이라고 강하게 표시된 부품','확인_4_치수.png',4)
with open(OUT+'확인_번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['번호','도면','품번','가로','세로','항목','이유']); w.writerows(rows)
for r in rows: print(r[0],r[2],r[3],r[4],r[6][:90])
