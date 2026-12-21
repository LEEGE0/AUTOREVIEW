import pickle,sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'); plt.rcParams['font.family']='NanumGothic'; plt.rcParams['axes.unicode_minus']=False
D=pickle.load(open('res/docs3.pkl','rb'))
def draw(ax,P,box,T=None,col='w'):
    x0,y0,x1,y1=box
    for p in P:
        if p[0]=='L':
            if x0<=p[1]<=x1 and y0<=p[2]<=y1: ax.plot([p[1],p[3]],[p[2],p[4]],color=col,lw=0.5)
        elif p[0]=='C':
            if x0<=p[1]<=x1 and y0<=p[2]<=y1: ax.add_patch(plt.Circle((p[1],p[2]),p[3],fill=False,color='c',lw=0.6))
        elif p[0]=='A':
            if x0<=p[1]<=x1 and y0<=p[2]<=y1:
                import matplotlib.patches as mp
                ax.add_patch(mp.Arc((p[1],p[2]),2*p[3],2*p[3],theta1=np.degrees(p[4]) if abs(p[4])<7 else p[4],theta2=np.degrees(p[5]) if abs(p[5])<7 else p[5],color='y',lw=0.5))
    if T:
        for t in T:
            if x0<=t[0]<=x1 and y0<=t[1]<=y1: ax.text(t[0],t[1],t[2],color='orange',fontsize=5)
    ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_aspect('equal'); ax.axis('off')
if __name__=='__main__':
    n=sys.argv[1]
    G,T,Dm=pickle.load(open('out/%s.pkl'%n,'rb')); P=pickle.load(open('prim/%s.pkl'%n,'rb'))
    print(set(len(p) for p in P if p[0]=='A'), [p for p in P if p[0]=='A'][:2])
    box=tuple(float(v) for v in sys.argv[2:6])
    fig,ax=plt.subplots(figsize=(16,16*(box[3]-box[1])/(box[2]-box[0])),facecolor='#0d1117'); draw(ax,P,box,T); fig.savefig(sys.argv[6],dpi=110,facecolor='#0d1117',bbox_inches='tight')
