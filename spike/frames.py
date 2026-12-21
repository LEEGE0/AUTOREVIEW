import pickle,numpy as np,sys,os
sys.path.insert(0,'/tmp/full'); import src
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name(); plt.rcParams['axes.unicode_minus']=False
D=pickle.load(open('res/docs3.pkl','rb')); OUT='/mnt/project-files/도어타공도_위치확인_v19/'; os.makedirs(OUT,exist_ok=True)
n='1f3faa8f852d'; G,T,Dm=pickle.load(open('out/%s.pkl'%n,'rb')); F=sorted(src.frames(G),key=lambda f:(-f[3],f[0])); P=pickle.load(open('prim/%s.pkl'%n,'rb'))
L=np.array([q[1:5] for q in P if q[0]=='L'],float).reshape(-1,4); C=np.array([q[1:4] for q in P if q[0]=='C'],float).reshape(-1,3)
print(len(F),[tuple(round(v) for v in f[:4]) for f in F])
for k,f in enumerate(F,1):
    x0,y0,x1,y1=f[:4]; m=(np.maximum(L[:,0],L[:,2])>=x0)&(np.minimum(L[:,0],L[:,2])<=x1)&(np.maximum(L[:,1],L[:,3])>=y0)&(np.minimum(L[:,1],L[:,3])<=y1)
    fig,ax=plt.subplots(figsize=(20,20*(y1-y0)/(x1-x0)),facecolor='#0f141a'); ax.set_facecolor('#0f141a'); ax.set_aspect('equal'); ax.axis('off')
    ax.add_collection(LineCollection(L[m].reshape(-1,2,2),colors='#c0c8d0',linewidths=0.45))
    for cx,cy,r in C[(C[:,0]>=x0)&(C[:,0]<=x1)&(C[:,1]>=y0)&(C[:,1]<=y1)]: ax.add_patch(plt.Circle((cx,cy),r,fill=False,color='#c0c8d0',lw=0.45))
    for t in T:
        if x0<=t[0]<=x1 and y0<=t[1]<=y1 and len(str(t[2]).strip())>=2: ax.text(t[0],t[1],str(t[2])[:40],color='#ffd040',fontsize=7,clip_on=True)
    ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_title('도면틀 %d번   %s'%(k,D[n]['meta']['name']),color='white',fontsize=14)
    fig.savefig(OUT+'도면틀_%d.png'%k,dpi=80,bbox_inches='tight',facecolor=fig.get_facecolor()); plt.close(fig)
