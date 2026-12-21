import pickle,collections,numpy as np,os,io,contextlib,csv
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp
from door import D
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name()
AL=pickle.load(open('res/alone.pkl','rb')); OUT='/mnt/project-files/도어_바닥판_구분_v13/'; os.makedirs(OUT,exist_ok=True)
COL={'도어':'#40d080','바닥판 타공':'#ff9a30','판단 못함':'#9aa3ad'}
def classify(ring,n,p,T):
    r=p['r']; c=((r[0]+r[2])/2,(r[1]+r[3])/2)
    V=[(abs(t[0]-c[0])+abs(t[1]-c[1]),str(t[2]).upper()) for t in T if ('VIEW' in str(t[2]).upper() or 'PLAN' in str(t[2]).upper())]
    v=min(V)[1] if V else ''
    if ring>3:
        if 'PLAN' in v or 'BOTTOM' in v: return '바닥판 타공','%s 안에 그려짐'%v.strip()
        if any(k in v for k in ('FRONT','REAR','SIDE')): return '도어','%s 안에 그려짐'%v.strip()
        return '판단 못함','뷰 이름을 찾지 못함'
    if p['t']>=3.0: return '바닥판 타공','따로 그려진 판, 두께 %sT'%p['t']
    return '판단 못함','따로 그려진 판, 두께 %sT'%p['t']
rows=[]; bydoc=collections.defaultdict(list)
Tc={}
for ring,n,p,s in AL:
    if n not in Tc: Tc[n]=pickle.load(open('out/%s.pkl'%n,'rb'))[1]
    k,why=classify(ring,n,p,Tc[n]); bydoc[n].append((k,why,p)); rows.append((D[n]['meta']['name'],p['pn'] or '(품번 없음)',p['t'],round(p['w']),round(p['h']),k,why,'O' if p['ok'] else 'X'))
print(collections.Counter(r[5] for r in rows)); print(collections.Counter((r[5],r[6].split(',')[0][:14]) for r in rows).most_common(12))
with open(OUT+'구분_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','품번','두께','가로','세로','내 판단','판단 근거','실제 부품과 일치']); w.writerows(sorted(rows))
nums=[]
want=['0507-K&J','1022-길상','0811-TS파워텍','1118-하나','0611-예스']
for i,wn in enumerate(want,1):
    n=[m for m in bydoc if D[m]['meta']['name'].startswith(wn)][0]; items=sorted(bydoc[n],key=lambda x:list(COL).index(x[0]))
    x=0; y=0; rowh=0; W=9000; pos=[]
    for k,why,p in items:
        q=dp.LIB[dp.KEYS[p['ki']]]['q']; w_,h_=float(q['w']),float(q['h'])
        if x+w_>W: x=0; y-=rowh+700; rowh=0
        pos.append((x,y-h_,k,why,p,q)); x+=w_+500; rowh=max(rowh,h_)
    ymin=min(a[1] for a in pos)-500
    fig,ax=plt.subplots(figsize=(20,max(5,20*(-ymin+900)/(W+200))),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
    for j,(X,Y,k,why,p,q) in enumerate(pos,1):
        ax.text(X,Y+float(q['h'])+60,'%d-%d'%(i,j),color='#ffffff',fontsize=16,fontweight='bold',va='bottom'); nums.append((i,j,D[n]['meta']['name'],p['pn'] or '(품번 없음)',p['t'],round(p['w']),round(p['h']),k,why))
        c=COL[k]; ax.add_patch(plt.Rectangle((X,Y),float(q['w']),float(q['h']),fill=False,color=c,lw=1.6))
        for a,b,d in q['H']: ax.add_patch(plt.Circle((X+float(a),Y+float(b)),max(float(d)/2,5),fill=False,color=c,lw=1))
        ax.text(X,Y-110,'[%s] %s %sT %dx%d'%(k,p['pn'] or '품번 없음',p['t'],round(p['w']),round(p['h'])),color=c,fontsize=10,va='top'); ax.text(X,Y-270,why,color=c,fontsize=8,va='top')
    ax.set_xlim(-100,W+100); ax.set_ylim(ymin,900)
    ax.set_title('그림 %d   %s   녹색 = 도어로 판단, 주황 = 바닥판 타공으로 판단, 회색 = 판단 못함'%(i,D[n]['meta']['name']),color='white',fontsize=13)
    fig.savefig(OUT+'구분_%d_%s.png'%(i,D[n]['meta']['name'].split('(')[0].replace('&','')),dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)
print(os.listdir(OUT))

with open(OUT+'번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['그림','번호','도면','품번','두께','가로','세로','내 판단','판단 근거']); w.writerows(nums)
print(len(nums))
