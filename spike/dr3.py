import pickle,collections,numpy as np,csv,os,sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import dv1,dv2,dv7
D=dv1.D; R=pickle.load(open('res/dr1.pkl','rb')); conf={(x['doc'],x['pi']):x for x in pickle.load(open('res/dv8.pkl','rb')) if x['true']}
out=sys.argv[1]; os.makedirs(out,exist_ok=True); BG=dv7.BG
def grp(n):
    t=D[n]['meta']['typ']; return 'PKI/옥내' if t in('PKI','옥내') else t
def sigtxt(sig): return '; '.join('%s%s x%d'%(('원 지름 ' if k[0]=='C' else '선 길이 '),k[1],c) for k,c in sig)
F=[r for r in R if any(o['v']=='전개도에 빠짐' for o in r[5])]
kc=collections.Counter(o['sig'] for r in F for o in r[5] if o['v']=='전개도에 빠짐')
F.sort(key=lambda r:-max(kc[o['sig']] for o in r[5] if o['v']=='전개도에 빠짐'))
pick=[]; seen=collections.Counter()
for r in F:
    s=max((o['sig'] for o in r[5] if o['v']=='전개도에 빠짐'),key=lambda z:kc[z])
    if seen[s]>=2: continue
    seen[s]+=1; pick.append(r)
    if len(pick)==10: break
rows=[]; cache={}
for im in range((len(pick)+4)//5):
    sub=pick[im*5:im*5+5]; kk=0; fig,axs=plt.subplots(1,5,figsize=(24,11),facecolor=BG)
    for j,ax in enumerate(axs):
        ax.set_facecolor(BG); ax.axis('off')
        if j>=len(sub): continue
        n,pi,box,xy,kl,ob=sub[j]; x=conf[(n,pi)]
        if n not in cache: cache[n]=dv2.load(n)
        T,L,C,A=cache[n]; cx_,cy_=(box[0]+box[2])/2,(box[1]+box[3])/2; hw=max((box[2]-box[0])/2+80,(box[3]-box[1])/4); hh=max((box[3]-box[1])/2+80,hw); vb=(cx_-hw,cy_-hh,cx_+hw,cy_+hh); dv7.draw_view(ax,L,C,vb,[])
        keep=[o['v'] for o in x['ob']]
        for o in x['ob']: o['v']='일치' if o['v']=='일치' else '기호로 그려짐'
        dv7.draw_door(ax,x,L,C,A)
        for o,v in zip(x['ob'],keep): o['v']=v
        fo=[o for o in ob if o['v']=='전개도에 빠짐']; gs=[]
        for o in fo:
            for g in gs:
                if any(max(abs(o['bb'][0]-q['bb'][0]),abs(o['bb'][1]-q['bb'][1]))<=300 for q in g): g.append(o); break
            else: gs.append([o])
        for g in gs:
            kk+=1; lab='%d-%d'%(11+im,kk); p=15
            b=(min(o['bb'][0] for o in g),min(o['bb'][1] for o in g),max(o['bb'][2] for o in g),max(o['bb'][3] for o in g))
            ax.add_patch(plt.Rectangle((b[0]-p,b[1]-p),b[2]-b[0]+2*p,b[3]-b[1]+2*p,fill=False,ec='#ff4d4d',lw=1.8,zorder=6))
            ax.text(b[2]+p+8,b[3]+p+8,lab,color='#ff4d4d',fontsize=12,zorder=7)
            sig=collections.Counter()
            for o in g:
                for k,c in o['sig']: sig[k]+=c
            rows.append((lab,D[n]['meta']['name'],x['pn'] or '',x['w'],x['h'],'도어타공도에는 있는데 전개도에 없음',sigtxt(tuple(sorted(sig.items()))),'%d/%d'%(round(g[0]['ke']*g[0]['kn']),g[0]['kn'])))
        ax.set_xlim(vb[0],vb[2]); ax.set_ylim(vb[1],vb[3]); ax.set_aspect('equal')
        ax.set_title('%s\n%s %dx%d'%(D[n]['meta']['name'][:26],x['pn'] or '품번 없음',x['w'],x['h']),color='w',fontsize=10)
    fig.suptitle('확인 %d  도어타공도에는 그려졌는데 도어 전개도에 타공이 없는 곳 (빨간 번호)'%(11+im),color='w',fontsize=14)
    fig.text(0.01,0.012,'흰선: 도어타공도(FRONT/REAR VIEW)   파란선: 도어 전개도의 타공   초록/노랑 테두리: 전개도 타공(도어타공도와 맞음)   빨강+번호: 도어타공도에만 있는 것',color='#c9d1d9',fontsize=9)
    fig.savefig('%s/확인_%d_도어_빠짐.png'%(out,11+im),dpi=100,facecolor=BG,bbox_inches='tight'); plt.close(fig)
with open(out+'/확인_11_12_번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['번호','도면','품번','길이','폭','표시','도어타공도의 모양','다른 도면에서 전개도에도 있던 비율']); w.writerows(rows)
allr=[]
for n,pi,box,xy,kl,ob in R:
    x=conf[(n,pi)]
    for o in ob:
        if o['v']=='전개도에 빠짐': allr.append((D[n]['meta']['name'],x['pn'] or '품번 없음',x['w'],x['h'],'다름(전개도에 빠짐)',sigtxt(o['sig'])))
with open(out+'/반대방향_표시목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','품번','길이','폭','표시','도어타공도의 모양']); w.writerows(sorted(allr))
S=[]
for g in ('PKO','옥외','PKI/옥내','전체'):
    B=[r for r in R if g=='전체' or grp(r[0])==g]; O=[o for r in B for o in r[5]]; c=collections.Counter(o['v'] for o in O); fl=[r for r in B if any(o['v']=='전개도에 빠짐' for o in r[5])]
    m=[o for o in O if o['v']=='일치']; det=np.mean([o['kn']>=10 and o['ke']>=.9 for o in m]) if m else 0
    S.append((g,len(B),len(O),c['일치'],c['근처에 타공 있음'],c['원래 타공 아닌 기호'],c['근거 부족'],c['전개도에 빠짐'],len(fl),len({r[0] for r in fl}),'%.0f%%'%(100*det)))
with open(out+'/반대방향_요약표.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['구분','확인된 도어','도어타공도 안의 그림 묶음','전개도와 일치','근처에 타공 있음','원래 타공 아닌 기호','근거 부족','전개도에 빠짐','빠짐 있는 도어','빠짐 있는 도면','빠졌을 때 잡히는 비율(추정)']); w.writerows(S)
print(S); print(rows)
