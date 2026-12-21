import pickle,collections,numpy as np,os,sys
sys.path.insert(0,'/tmp/full'); import src
from door import D
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name()
A=[o for o in pickle.load(open('res/alone.pkl','rb')) if o[0]<=3]
OUT='/mnt/project-files/따로그려진판_확인_v12/'; os.makedirs(OUT,exist_ok=True)
want=['0507-K&J','1022-길상','0811-TS파워텍','1118-하나','0611-예스']; k=0
for w in want:
    S=[o for o in A if D[o[1]]['meta']['name'].startswith(w)]
    if not S: continue
    n=S[0][1]; name=D[n]['meta']['name']; P=pickle.load(open('prim/%s.pkl'%n,'rb')); G,T,Dm=pickle.load(open('out/%s.pkl'%n,'rb')); F=src.frames(G)
    L=np.array([q[1:5] for q in P if q[0]=='L'],float).reshape(-1,4); C=np.array([q[1:4] for q in P if q[0]=='C'],float).reshape(-1,3)
    x0=min(o[2]['r'][0] for o in S)-1500; y0=min(o[2]['r'][1] for o in S)-1500; x1=max(o[2]['r'][2] for o in S)+1500; y1=max(o[2]['r'][3] for o in S)+1500
    fig,(a1,a2)=plt.subplots(1,2,figsize=(26,12),facecolor='#0f141a',gridspec_kw={'width_ratios':[1,1.6]})
    for ax in (a1,a2): ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
    # overview
    sub=L[::max(1,len(L)//60000)]; a1.add_collection(LineCollection(sub.reshape(-1,2,2),colors='#6b7480',linewidths=0.3))
    for f in F: a1.add_patch(plt.Rectangle((f[0],f[1]),f[2]-f[0],f[3]-f[1],fill=False,color='#40a0ff',lw=1))
    a1.add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color='#ffd040',lw=2))
    a1.set_xlim(L[:,[0,2]].min(),L[:,[0,2]].max()); a1.set_ylim(L[:,[1,3]].min(),L[:,[1,3]].max()); a1.set_title('도면 전체 (파란 사각형 = 도면틀, 노란 사각형 = 오른쪽 확대 위치)',color='white',fontsize=12)
    m=(np.maximum(L[:,0],L[:,2])>=x0)&(np.minimum(L[:,0],L[:,2])<=x1)&(np.maximum(L[:,1],L[:,3])>=y0)&(np.minimum(L[:,1],L[:,3])<=y1)
    a2.add_collection(LineCollection(L[m].reshape(-1,2,2),colors='#c0c8d0',linewidths=0.5))
    for cx,cy,r in C[(C[:,0]>=x0)&(C[:,0]<=x1)&(C[:,1]>=y0)&(C[:,1]<=y1)]: a2.add_patch(plt.Circle((cx,cy),r,fill=False,color='#c0c8d0',lw=0.5))
    for f in F: a2.add_patch(plt.Rectangle((f[0],f[1]),f[2]-f[0],f[3]-f[1],fill=False,color='#40a0ff',lw=1.2))
    for t in T:
        if x0<=t[0]<=x1 and y0<=t[1]<=y1 and len(str(t[2]).strip())>=2: a2.text(t[0],t[1],str(t[2])[:40],color='#ffffff',fontsize=7,clip_on=True)
    for _,_,p,s in S:
        r=p['r']; a2.add_patch(plt.Rectangle((r[0],r[1]),r[2]-r[0],r[3]-r[1],fill=False,color='#ffd040',lw=1.8))
        a2.text(r[0],r[1]-90,'%s %sT %dx%d'%(p['pn'] or '품번 없음',p['t'],round(p['w']),round(p['h'])),color='#ffd040',fontsize=9)
    a2.set_xlim(x0,x1); a2.set_ylim(y0,y1); a2.set_title('%s : 노란 사각형 = 따로 그려진 판에 맞춰진 형상, 흰 글자 = 도면의 원래 문자'%name,color='white',fontsize=12)
    k+=1; fn=OUT+'따로그려진판_%d_%s.png'%(k,name.split('(')[0].replace('&','')); fig.savefig(fn,dpi=110,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)
    print(fn,len(S),[ (round(o[2]['r'][0]),round(o[2]['r'][1])) for o in S],[t[2] for t in T if x0<=t[0]<=x1 and y0<=t[1]<=y1][:25])
