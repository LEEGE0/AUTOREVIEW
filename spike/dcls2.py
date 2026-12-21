import pickle,collections,numpy as np,io,contextlib,csv,os
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp, cls15
from door import D
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name(); plt.rcParams['axes.unicode_minus']=False
rows=pickle.load(open('res/dcls_all.pkl','rb')); Q={(n,q['pi']):q for n,A,ps in dp.X for q in ps}
OUT='/mnt/project-files/도어_일반부품_자동구분_v16/'; os.makedirs(OUT,exist_ok=True)
lab=set()
for ring,n,p,s in cls15.AL: lab.add((p['pn'],p['t'],round(max(p['w'],p['h'])),round(min(p['w'],p['h']))))
G=collections.defaultdict(list)
for r in rows: G[(r[7]>=0.5,r[2],r[3],max(r[4],r[5]),min(r[4],r[5]),r[6])].append(r)
def top(isdoor,k):
    c=[(len({r[0] for r in v}),key,v) for key,v in G.items() if key[0]==isdoor and (key[1],key[2],key[3],key[4]) not in lab and key[3]>=1000]
    c.sort(key=lambda x:-x[0]); return c[:k]
nums=[]
for i,(isdoor,title,col) in enumerate(((True,'도어로 판단한 형상 (판정받지 않은 것 중 가장 많이 나오는 순)','#40d080'),(False,'일반부품으로 판단한 형상 (판정받지 않은 것 중 가장 많이 나오는 순)','#9aa3ad')),9):
    items=top(isdoor,12)
    for c0 in range(0,12,6):
        part=items[c0:c0+6]; x=0; y=0; rowh=0; W=6800; pos=[]
        for nd,key,v in part:
            q=Q[(v[0][0],v[0][1])]; w_,h_=float(q['w']),float(q['h'])
            if x+w_>W: x=0; y-=rowh+800; rowh=0
            pos.append((x,y-h_,nd,key,q)); x+=w_+500; rowh=max(rowh,h_)
        ymin=min(a[1] for a in pos)-500
        fig,ax=plt.subplots(figsize=(20,max(5,20*(-ymin+900)/(W+200))),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
        for j,(X,Y,nd,key,q) in enumerate(pos,c0+1):
            ax.add_patch(plt.Rectangle((X,Y),float(q['w']),float(q['h']),fill=False,color=col,lw=1.8))
            for a,b,d in q['H']: ax.add_patch(plt.Circle((X+float(a),Y+float(b)),max(float(d)/2,5),fill=False,color=col,lw=1.2))
            ax.text(X,Y+float(q['h'])+60,'%d-%d'%(i,j),color='white',fontsize=20,va='bottom')
            ax.text(X,Y-110,'%s %sT %dx%d'%(key[1] or '품번 없음',key[2],round(float(q['w'])),round(float(q['h']))),color=col,fontsize=12,va='top'); ax.text(X,Y-290,'%d개 도면에 있음'%nd,color=col,fontsize=10,va='top')
            nums.append((i,j,'도어' if isdoor else '일반부품',key[1] or '(품번 없음)',key[2],round(float(q['w'])),round(float(q['h'])),key[5],nd))
        ax.set_xlim(-100,W+100); ax.set_ylim(ymin,900); ax.set_title('그림 %d (%d번~%d번)   %s'%(i,c0+1,c0+len(part),title),color='white',fontsize=14)
        fig.savefig(OUT+'확인_%d_%02d-%02d.png'%(i,c0+1,c0+len(part)),dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)
with open(OUT+'확인_번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['그림','번호','내 판단','품번','두께','가로','세로','타공수','있는 도면 수']); w.writerows(nums)
with open(OUT+'전체_큰판부품_자동구분.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','품번','두께','가로','세로','타공수','도어일 점수','판단']); 
    for r in sorted(rows,key=lambda r:(D[r[0]]['meta']['name'],-r[7])): w.writerow([D[r[0]]['meta']['name'],r[2] or '(품번 없음)',r[3],r[4],r[5],r[6],round(r[7],2),'도어' if r[7]>=0.5 else '일반부품'])
print(os.listdir(OUT)); print(nums)
