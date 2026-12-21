import pickle,collections,numpy as np,os,io,contextlib,csv
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp
from door import D
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name(); plt.rcParams['axes.unicode_minus']=False
AL=pickle.load(open('res/alone.pkl','rb')); OUT='/mnt/project-files/도어_일반부품_미정_v14/'; os.makedirs(OUT,exist_ok=True)
known_pn=('KI-54E','KI-29A','KI-29D','KI-13D','KI-59D')
def known(p):
    pn=p['pn']; t=p['t']; w=round(max(p['w'],p['h'])); h=round(min(p['w'],p['h']))
    if pn: return pn.startswith(known_pn)
    return (t>=3 and w==2347) or h==690 or (t,w,h) in {(2.0,1561,967),(2.0,1561,1069),(2.0,1564,956),(2.0,2364,957),(2.0,518,518),(2.0,780,254)}
S={}
for ring,n,p,s in AL:
    if known(p): continue
    e=S.setdefault(p['ki'],dict(p=p,docs=[])); e['docs'].append(D[n]['meta']['name'])
def grp(p):
    if p['pn']: return 0
    return 1 if p['t']==2.0 else 2
G=collections.defaultdict(list)
for ki,e in S.items(): G[grp(e['p'])].append((ki,e))
titles={0:'품번 있는 미정 형상',1:'품번 없는 2.0T 미정 형상',2:'품번 없는 2.3T, 3.2T 미정 형상'}; nums=[]
for g in (0,1,2):
    i=6+g; items=sorted(G[g],key=lambda x:(x[1]['p']['pn'] or '',-max(x[1]['p']['w'],x[1]['p']['h']),-min(x[1]['p']['w'],x[1]['p']['h'])))
    x=0; y=0; rowh=0; W=9000; pos=[]
    for ki,e in items:
        q=dp.LIB[dp.KEYS[ki]]['q']; w_,h_=float(q['w']),float(q['h'])
        if x+w_>W: x=0; y-=rowh+800; rowh=0
        pos.append((x,y-h_,e,q)); x+=w_+500; rowh=max(rowh,h_)
    ymin=min(a[1] for a in pos)-500
    fig,ax=plt.subplots(figsize=(20,max(5,20*(-ymin+900)/(W+200))),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
    for j,(X,Y,e,q) in enumerate(pos,1):
        p=e['p']; c='#ffd040'; ax.add_patch(plt.Rectangle((X,Y),float(q['w']),float(q['h']),fill=False,color=c,lw=1.6))
        for a,b,d in q['H']: ax.add_patch(plt.Circle((X+float(a),Y+float(b)),max(float(d)/2,5),fill=False,color=c,lw=1))
        ax.text(X,Y+float(q['h'])+60,'%d-%d'%(i,j),color='white',fontsize=16,fontweight='bold',va='bottom')
        ax.text(X,Y-110,'%s %sT %dx%d'%(p['pn'] or '품번 없음',p['t'],round(p['w']),round(p['h'])),color=c,fontsize=10,va='top'); ax.text(X,Y-270,'%d개 도면에서 찾음'%len(set(e['docs'])),color=c,fontsize=8,va='top')
        nums.append((i,j,p['pn'] or '(품번 없음)',p['t'],round(p['w']),round(p['h']),len(q['H']),len(set(e['docs'])),' / '.join(sorted(set(e['docs']))[:3])))
    ax.set_xlim(-100,W+100); ax.set_ylim(ymin,900); ax.set_title('그림 %d   %s (도어인지 일반부품인지 미정)'%(i,titles[g]),color='white',fontsize=13)
    fig.savefig(OUT+'미정_%d.png'%i,dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig); print(i,len(pos))
with open(OUT+'미정_번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['그림','번호','품번','두께','가로','세로','타공수','찾은 도면 수','도면 예']); w.writerows(nums)
