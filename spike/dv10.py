# flagged doors in both directions on one picture. usage: dv10.py OUT PREFIX FIRSTNO PERFIG [doc:pi,...]
import pickle,collections,numpy as np,sys,os,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import dv1,dv2,dv7
D=dv1.D; BG=dv7.BG
B={(x['doc'],x['pi']):x for x in pickle.load(open('res/dv11.pkl','rb'))}
def flags(k):
    f=[o for o in B[k]['ob'] if o['fin']=='다름']; r=[dict(bb=v[1]) for v in B[k]['rv'] if v[0]=='다름']
    return f,r
def group(obs,bbf):
    gs=[]
    for o in obs:
        b=bbf(o); hit=[g for g in gs if b[0]<=g[2]+120 and b[2]>=g[0]-120 and b[1]<=g[3]+120 and b[3]>=g[1]-120]
        for g in hit: gs.remove(g); b=(min(b[0],g[0]),min(b[1],g[1]),max(b[2],g[2]),max(b[3],g[3]))
        gs.append(b)
    return gs
def panel(ax,k,no,start,cache):
    x=B[k]; n=k[0]
    if n not in cache: cache.clear(); cache[n]=dv2.load(n)
    T,L,C,A=cache[n]; a,b,c,r,box=dv7.door_geom(x,L,C,A); G=dv7.tf(x,x['xy']); vb=(box[0]-60,box[1]-60,box[2]+60,box[3]+60)
    ax.set_facecolor(BG); ax.axis('off'); dv7.draw_view(ax,L,C,vb,[])
    ax.add_patch(plt.Rectangle(box[:2],box[2]-box[0],box[3]-box[1],fill=False,ec='#3a6ea5',lw=.8,ls=':'))
    for p,q in zip(a,b): ax.plot([p[0],q[0]],[p[1],q[1]],color='#58a6ff',lw=1.1,zorder=3)
    for cc,rr in zip(c,r): ax.add_patch(plt.Circle(cc,rr,fill=False,color='#58a6ff',lw=1.1,zorder=3))
    f,rv=flags(k); i=start; labs=[]
    fb=lambda o:(*G[o['idx']].min(0),*G[o['idx']].max(0))
    for bs,col,kind in ((group(f,fb),'#ff4d4d','전개도에만 있음'),(group(rv,lambda o:o['bb']),'#ff9f1c','도어타공도에만 있음')):
        for g in bs:
            i+=1; lab='%d-%d'%(no,i); p=18; ax.add_patch(plt.Rectangle((g[0]-p,g[1]-p),g[2]-g[0]+2*p,g[3]-g[1]+2*p,fill=False,ec=col,lw=1.8,zorder=6)); ax.text(g[2]+p+6,g[3]+p,lab,color=col,fontsize=15,weight='bold',zorder=7); labs.append((lab,kind,g))
    ax.set_xlim(vb[0],vb[2]); ax.set_ylim(vb[1],vb[3]); ax.set_aspect('equal'); ax.set_title('%s\n%s %dx%d'%(D[n]['meta']['name'][:24],x['pn'] or '품번 없음',x['w'],x['h']),color='w',fontsize=10)
    return i,labs
if __name__=='__main__':
    out,pre,no,per=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); os.makedirs(out,exist_ok=True)
    K=[(s.split(':')[0],int(s.split(':')[1])) for s in sys.argv[5].split(',')] if len(sys.argv)>5 else sorted(k for k in B if any(flags(k)))
    print(len(K),'doors'); cache={}
    for j in range(0,len(K),per):
        fig,axs=plt.subplots(1,per,figsize=(4.6*per,12.5),facecolor=BG); i=0
        for ax in np.atleast_1d(axs): ax.axis('off')
        for ax,k in zip(np.atleast_1d(axs),K[j:j+per]):
            i,labs=panel(ax,k,no+j//per,i,cache); print(k[0],k[1],D[k[0]]['meta']['name'][:20],[(l,t) for l,t,_ in labs])
        fig.suptitle('확인 %d  도어타공도와 도어 전개도가 다른 곳'%(no+j//per),color='w',fontsize=14)
        fig.text(.01,.01,'흰선: 도어타공도   파란선: 도어 전개도   빨강: 전개도에만 있는 타공   주황: 도어타공도에만 있는 것',color='#c9d1d9',fontsize=10)
        fig.savefig('%s/%s_%d.png'%(out,pre,no+j//per),dpi=110,facecolor=BG,bbox_inches='tight'); plt.close(fig)
