import pickle,collections,numpy as np,sys,os,csv
sys.path.insert(0,'/tmp/full'); import review
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name(); plt.rcParams['axes.unicode_minus']=False
D=pickle.load(open('res/docs3.pkl','rb')); MV=pickle.load(open('res/mate_viol.pkl','rb')); PC=pickle.load(open('res/poschk.pkl','rb'))[1]
OUT='/mnt/project-files/검도_1차_v18/'; os.makedirs(OUT,exist_ok=True)
def sheet(n,tag,fig_no):
    name=D[n]['meta']['name']; rs=review.review_doc(n); c=collections.Counter(r['st'] if r['lv'] else ('클로버제외 정상' if r.get('clover') and r['st']=='정상' else r['st']) for r in rs)
    fl=sorted([r for r in rs if r['lv']>=1],key=lambda r:(-r['lv'],r['st'],r['pn']))
    mates=[m for m in MV if m[0]==n]; devs=[r for r in PC[1:] if r[0]==name]
    x=0;y=0;rowh=0;W=7000;pos=[]
    for r in fl:
        g=r['g']
        if x+g['w']>W and x>0: x=0;y-=rowh+900;rowh=0
        pos.append((x,y-g['h'],r)); x+=max(g['w'],1500)+600; rowh=max(rowh,g['h'])
    ymin=(min(p[1] for p in pos) if pos else 0)-700
    fig,ax=plt.subplots(figsize=(22,max(6,22*(-ymin+1500)/(W+200))),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off'); rows=[]
    for j,(X,Y,r) in enumerate(pos,1):
        g=r['g']; col='#ff5050' if r['lv']==2 else '#ffb040'
        if g['L']: ax.add_collection(LineCollection([[(X+a,Y+b),(X+c_,Y+d)] for a,b,c_,d in g['L']],colors='#7f8894',linewidths=0.6))
        for a,b,d in g['C']: ax.add_patch(plt.Circle((X+a,Y+b),max(d/2,4),fill=False,color='#c8d0d8',lw=0.7))
        for a,b,d in r.get('only_this',[]): ax.add_patch(plt.Circle((X+a,Y+b),max(d/2,4)+14,fill=False,color='#ff5050',lw=1.8))
        for a,b,d in r.get('only_past',[]): ax.add_patch(plt.Circle((X+a,Y+b),max(d/2,4)+14,fill=False,color='#40a0ff',lw=1.8,ls='--'))
        ax.text(X,Y+g['h']+60,'%d-%d'%(fig_no,j),color='white',fontsize=18,va='bottom')
        ax.text(X,Y-100,'[%s·%s] %s  %gx%g'%(r['st'],'강' if r['lv']==2 else '약',r['pn'],round(g['w'],1),round(g['h'],1)),color=col,fontsize=11,va='top')
        why=r['why']; 
        for li,s in enumerate([why[i:i+46] for i in range(0,len(why),46)][:3]): ax.text(X,Y-290-170*li,s,color=col,fontsize=8.5,va='top')
        rows.append(('%d-%d'%(fig_no,j),name,r['pn'],round(g['w'],1),round(g['h'],1),r['st'],'강' if r['lv']==2 else '약',r['why']))
    ax.set_xlim(-100,W+100); ax.set_ylim(ymin,1500)
    head='그림 %d  검도: %s   품번 부품 %d개 중 정상 %d, 클로버 제외 정상 %d, 근거 부족 %d, 표시 %d (강 %d, 약 %d)'%(fig_no,name,len(rs),c['정상'],c['클로버제외 정상'],c['근거부족'],len(fl),sum(r['lv']==2 for r in fl),sum(r['lv']==1 for r in fl))
    ax.text(0,1350,head,color='white',fontsize=13); ax.text(0,1130,'빨간 원 = 이 도면에만 있는 타공/마킹,  파란 점선 원 = 과거 도면에는 있는데 이 도면에 없는 것   |   체결 타공 불일치 %d건, 기기 취부 간격 불일치 %d건'%(len(mates),len(devs)),color='#c8d0d8',fontsize=11)
    fig.savefig(OUT+'검도_%s.png'%tag,dpi=100,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)
    for m in mates: rows.append(('',name,'%s + %s'%(m[1],m[2]),'','','체결타공','','두 부품이 늘 공유하던 타공 간격이 이 도면에서 맞지 않음'))
    for d in devs: rows.append(('',name,d[1],d[3],'','기기취부','','부품의 기기 취부 타공 간격이 조립도 기기 배치와 맞지 않음: %s'%d[4]))
    print(head,'mates',len(mates),'devs',len(devs)); return rows
rows=sheet('bfb2c7c3e2bc','0921-이룸PKO-2면',1)+sheet('1f3faa8f852d','0811-금정PKI-2면',2)
with open(OUT+'검도_표시목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['번호','도면','품번','가로','세로','항목','강도','이유']); w.writerows(rows)
