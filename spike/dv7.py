import pickle,sys,os,collections,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'); plt.rcParams['font.family']='NanumGothic'; plt.rcParams['axes.unicode_minus']=False
import dv1,dv2
D=dv1.D; conf=pickle.load(open('res/dv6.pkl','rb')); BAD=('자리에 아무것도 없음','어긋남')
COL={'일치':'#3fb950','기호로 그려짐':'#d29922','원래 안 그리는 종류':'#6e7681','자리에 아무것도 없음':'#ff4d4d','어긋남':'#ff4d4d'}
BG='#0d1117'
def tf(x,P):
    a,f,dx,dy=x['pl']; return dv1.tr(P,a,f)+[dx,dy]
def door_geom(x,L,C,A):
    bb=D[x['doc']]['parts'][x['pi']]['bb']; x0,y0,x1,y1=bb; cx,cy=(x0+x1)/2,(y0+y1)/2
    m=(np.minimum(L[:,0],L[:,2])>=x0-1)&(np.maximum(L[:,0],L[:,2])<=x1+1)&(np.minimum(L[:,1],L[:,3])>=y0-1)&(np.maximum(L[:,1],L[:,3])<=y1+1); Lp=L[m]
    mc=(C[:,0]>=x0)&(C[:,0]<=x1)&(C[:,1]>=y0)&(C[:,1]<=y1); Cp=C[mc]; Cp=Cp[~np.isin(np.round(2*Cp[:,2],1),dv1.MARK)]
    a=tf(x,Lp[:,:2]-[cx,cy]); b=tf(x,Lp[:,2:]-[cx,cy]); c=tf(x,Cp[:,:2]-[cx,cy]) if len(Cp) else np.zeros((0,2))
    hw,hh=(x1-x0)/2,(y1-y0)/2; cor=tf(x,np.array([[-hw,-hh],[hw,hh]])); box=(cor[:,0].min(),cor[:,1].min(),cor[:,0].max(),cor[:,1].max())
    return a,b,c,Cp[:,2],box
def draw_view(ax,L,C,box,bbs):
    x0,y0,x1,y1=box
    m=(np.maximum(L[:,0],L[:,2])>=x0)&(np.minimum(L[:,0],L[:,2])<=x1)&(np.maximum(L[:,1],L[:,3])>=y0)&(np.minimum(L[:,1],L[:,3])<=y1)
    for l in L[m]: ax.plot([l[0],l[2]],[l[1],l[3]],color='#c9d1d9',lw=0.6,zorder=1)
    mc=(C[:,0]>=x0)&(C[:,0]<=x1)&(C[:,1]>=y0)&(C[:,1]<=y1)
    for c in C[mc]: ax.add_patch(plt.Circle((c[0],c[1]),c[2],fill=False,color='#c9d1d9',lw=0.6,zorder=1))
def draw_door(ax,x,L,C,A,num=None,only_bad=False,k0=0):
    a,b,c,r,box=door_geom(x,L,C,A); G=tf(x,x['xy']); k=k0; labs=[]
    for o in x['ob']:
        Q=G[o['idx']]; col=COL[o['v']]; bad=o['v'] in BAD
        if only_bad and not bad: col='#3fb950' if o['v']=='일치' else ('#d29922' if o['v']=='기호로 그려짐' else '#6e7681')
        p=12; q0=Q.min(0)-p; q1=Q.max(0)+p
        ax.add_patch(plt.Rectangle(q0,*(q1-q0),fill=False,ec=col,lw=1.6 if bad else 0.9,zorder=4))
        if bad:
            k+=1; lab='%s-%d'%(num,k) if num else str(k); labs.append((lab,o))
            ax.text(q1[0]+8,q1[1]+8,lab,color='#ff4d4d',fontsize=11,fontweight='bold',zorder=5)
    # door cut geometry (inner only) in cyan
    I=40; inn=(np.minimum(a[:,0],b[:,0])>box[0]+I)&(np.maximum(a[:,0],b[:,0])<box[2]-I)&(np.minimum(a[:,1],b[:,1])>box[1]+I)&(np.maximum(a[:,1],b[:,1])<box[3]-I)
    for p_,q_ in zip(a[inn],b[inn]): ax.plot([p_[0],q_[0]],[p_[1],q_[1]],color='#58a6ff',lw=1.0,zorder=3)
    for cc,rr in zip(c,r):
        if box[0]+I<cc[0]<box[2]-I and box[1]+I<cc[1]<box[3]-I: ax.add_patch(plt.Circle(cc,rr,fill=False,color='#58a6ff',lw=1.0,zorder=3))
    return box,labs
def legend(fig):
    fig.text(0.01,0.012,'흰선: 도어타공도(FRONT/REAR VIEW)   파란선: 도어 전개도의 타공   초록 테두리: 일치   노랑: 기호로 그려짐(자리는 맞음)   회색: 원래 안 그리는 종류   빨강+번호: 확인 필요',color='#c9d1d9',fontsize=9)
if __name__=='__main__':
    out=sys.argv[1]; os.makedirs(out,exist_ok=True)
    # 1) sample drawing overlay, per view
    n='1f3faa8f852d'; T,L,C,A=dv2.load(n); bbs=[]; V=dv1.views(n,T,L,C); X=[x for x in conf if x['doc']==n and x['true']]
    for vi,(k,b) in enumerate(V):
        fig,ax=plt.subplots(figsize=(13,13*(b[3]-b[1])/(b[2]-b[0])),facecolor=BG); ax.set_facecolor(BG); draw_view(ax,L,C,b,bbs)
        for x in X:
            if x['vi']==vi:
                box,_=draw_door(ax,x,L,C,A); ax.text((box[0]+box[2])/2,box[3]+30,(x['pn'] or '품번 없음')+' %dx%d'%(x['w'],x['h']),color='#58a6ff',fontsize=10,ha='center')
        ax.set_xlim(b[0],b[2]); ax.set_ylim(b[1],b[3]+120); ax.set_aspect('equal'); ax.axis('off')
        ax.set_title('예시  0811-금정 PKI-2면  %s  도어타공도 위에 도어 전개도를 겹친 그림'%('FRONT VIEW' if k=='F' else 'REAR VIEW'),color='w',fontsize=13); legend(fig)
        fig.savefig('%s/예시_겹침_%s.png'%(out,'FRONT' if k=='F' else 'REAR'),dpi=120,facecolor=BG,bbox_inches='tight'); plt.close(fig)
    # 2) numbered confirmation images: flagged objects in verified doors, most common kinds first
    F=[x for x in conf if x['true'] and any(o['v'] in BAD for o in x['ob'])]
    kc=collections.Counter(o['sig'] for x in F for o in x['ob'] if o['v'] in BAD)
    F.sort(key=lambda x:-max(kc[o['sig']] for o in x['ob'] if o['v'] in BAD))
    pick=[]; seen=collections.Counter()
    for x in F:
        s=max((o['sig'] for o in x['ob'] if o['v'] in BAD),key=lambda z:kc[z])
        if seen[s]>=2: continue
        seen[s]+=1; pick.append(x)
        if len(pick)==8: break
    rows=[]; cache={}
    for im in range(2):
        fig,axs=plt.subplots(1,4,figsize=(20,11),facecolor=BG)
        for j,ax in enumerate(axs):
            ax.set_facecolor(BG); ax.axis('off')
            if im*4+j>=len(pick): continue
            x=pick[im*4+j]; n=x['doc']
            if n not in cache: cache[n]=dv2.load(n)
            T,L,C,A=cache[n]; num='%d'%(im*4+j+1)
            a,b,c,r,box=door_geom(x,L,C,A); vb=(box[0]-80,box[1]-80,box[2]+80,box[3]+80); draw_view(ax,L,C,vb,[]); _,labs=draw_door(ax,x,L,C,A,num=num)
            ax.set_xlim(vb[0],vb[2]); ax.set_ylim(vb[1],vb[3]); ax.set_aspect('equal')
            ax.set_title('%s번 도어\n%s\n%s %dx%d %sT'%(num,D[n]['meta']['name'][:26],x['pn'] or '품번 없음',x['w'],x['h'],x['t']),color='w',fontsize=10)
            for lab,o in labs: rows.append((lab,D[n]['meta']['name'],x['pn'] or '',x['w'],x['h'],o['v'],'; '.join('%s%s x%d'%(('원 지름 ' if k[0]=='C' else '선 길이 '),k[1],c_) for k,c_ in o['sig'])))
        fig.suptitle('확인 %d  도어타공도에는 안 보이는데 도어 전개도에만 있는 타공 (빨간 번호)'%(im+5),color='w',fontsize=14); legend(fig)
        fig.savefig('%s/확인_%d_도어.png'%(out,im+5),dpi=110,facecolor=BG,bbox_inches='tight'); plt.close(fig)
    import csv
    with open('%s/확인_번호_목록.csv'%out,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['번호','도면','품번','길이','폭','판정','타공 구성']); w.writerows(rows)
    print(len(F),len(pick),rows)
