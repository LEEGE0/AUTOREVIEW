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
items=sorted(G[1],key=lambda x:(-max(x[1]['p']['w'],x[1]['p']['h']),-min(x[1]['p']['w'],x[1]['p']['h'])))
old=sorted(G[1],key=lambda x:(x[1]['p']['pn'] or '',-max(x[1]['p']['w'],x[1]['p']['h']),-min(x[1]['p']['w'],x[1]['p']['h'])))
assert [k for k,_ in items]==[k for k,_ in old]
for c in range(0,len(items),6):
    part=items[c:c+6]; x=0; y=0; rowh=0; W=6200; pos=[]
    for ki,e in part:
        q=dp.LIB[dp.KEYS[ki]]['q']; w_,h_=float(q['w']),float(q['h'])
        if x+w_>W: x=0; y-=rowh+800; rowh=0
        pos.append((x,y-h_,e,q)); x+=w_+500; rowh=max(rowh,h_)
    ymin=min(a_[1] for a_ in pos)-500
    fig,ax=plt.subplots(figsize=(20,max(5,20*(-ymin+900)/(W+200))),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
    for j,(X,Y,e,q) in enumerate(pos,c+1):
        p=e['p']; col='#ffd040'; ax.add_patch(plt.Rectangle((X,Y),float(q['w']),float(q['h']),fill=False,color=col,lw=1.8))
        for a_,b,d in q['H']: ax.add_patch(plt.Circle((X+float(a_),Y+float(b)),max(float(d)/2,5),fill=False,color=col,lw=1.2))
        ax.text(X,Y+float(q['h'])+60,'7-%d'%j,color='white',fontsize=20,va='bottom')
        ax.text(X,Y-110,'%s %sT %dx%d'%(p['pn'] or '품번 없음',p['t'],round(p['w']),round(p['h'])),color=col,fontsize=12,va='top'); ax.text(X,Y-290,'%d개 도면에서 찾음'%len(set(e['docs'])),color=col,fontsize=10,va='top')
    ax.set_xlim(-100,W+100); ax.set_ylim(ymin,900); ax.set_title('그림 7 (%d번~%d번)   품번 없는 2.0T 미정 형상'%(c+1,c+len(part)),color='white',fontsize=14)
    fn=OUT+'미정_7_%02d-%02d.png'%(c+1,c+len(part)); fig.savefig(fn,dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig); print(fn)
