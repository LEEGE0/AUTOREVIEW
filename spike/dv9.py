import pickle,collections,numpy as np,csv,os,sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import dv1,dv2,dv7
D=dv1.D; conf=pickle.load(open('res/dv8.pkl','rb')); out=sys.argv[1]; os.makedirs(out,exist_ok=True)
BG=dv7.BG; BAD=('자리에 아무것도 없음','어긋남')
def disp(o):
    if o['fv'] in BAD: return '다름'
    if o['fv'].startswith('질문'): return '질문'
    if o['fv'].endswith('(사용자 판정)'): return '원래 안 그리는 종류'
    return o['fv']
dv7.COL.update({'다름':'#ff4d4d','질문':'#ff9f1c'})
def sigtxt(sig): return '; '.join('%s%s x%d'%(('원 지름 ' if k[0]=='C' else '선 길이 '),k[1],c) for k,c in sig)
V=[x for x in conf if x['true']]
rows=[]
for x in V:
    for oi,o in enumerate(x['ob']):
        d=disp(o)
        if d in('다름','질문'):
            rows.append((D[x['doc']]['meta']['name'],x['pn'] or '품번 없음',x['w'],x['h'],d,o.get('kind') or '',sigtxt(o['sig']),'명판홀 높이 %.0f%% (다른 도면에서 이 높이 이하 %.0f%%)'%(100*o['vpos'],100*o['vshare']) if d=='질문' else ''))
rows.sort()
with open(out+'/검도_표시목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','품번','길이','폭','표시','종류','타공 구성','비고']); w.writerows(rows)
def grp(n):
    t=D[n]['meta']['typ']; return 'PKI/옥내' if t in('PKI','옥내') else t
S=[]
for g in ('PKO','옥외','PKI/옥내','전체'):
    B=[x for x in conf if g=='전체' or grp(x['doc'])==g]; Bv=[x for x in B if x['true']]; O=[o for x in Bv for o in x['ob']]; c=collections.Counter(disp(o) for o in O)
    S.append((g,len(B),len(Bv),len(O),c['일치'],c['기호로 그려짐'],c['원래 안 그리는 종류'],c['다름'],len([x for x in Bv if any(disp(o)=='다름' for o in x['ob'])]),c['질문'],len([x for x in Bv if any(disp(o)=='질문' for o in x['ob'])])))
with open(out+'/요약표.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['구분','도어타공도에 놓인 도어','확인된 도어(60% 이상 일치)','타공 묶음','일치','기호로 그려짐','원래 안 그리는 종류(명판홀·손잡이·팬 포함)','다름','다름 있는 도어','질문','질문 있는 도어']); w.writerows(S)
print(S)
# 확인 9, 10: remaining 다름 flags, most common kinds first, max 2 doors per kind
F=[x for x in V if any(disp(o)=='다름' for o in x['ob'])]
kc=collections.Counter(o['sig'] for x in F for o in x['ob'] if disp(o)=='다름')
F.sort(key=lambda x:-max(kc[o['sig']] for o in x['ob'] if disp(o)=='다름'))
pick=[]; seen=collections.Counter()
for x in F:
    s_=max((o['sig'] for o in x['ob'] if disp(o)=='다름'),key=lambda z:kc[z])
    if seen[s_]>=2: continue
    seen[s_]+=1; pick.append(x)
    if len(pick)==10: break
cache={}; lab=[]
for im in range((len(pick)+4)//5):
    sub=pick[im*5:im*5+5]; kk=0; fig,axs=plt.subplots(1,5,figsize=(24,11),facecolor=BG)
    for j,ax in enumerate(axs):
        ax.set_facecolor(BG); ax.axis('off')
        if j>=len(sub): continue
        x=sub[j]; n=x['doc']
        if n not in cache: cache[n]=dv2.load(n)
        T,L,C,A=cache[n]
        for o in x['ob']: o['v_keep']=o['v']; o['v']=('자리에 아무것도 없음' if disp(o)=='다름' else disp(o))
        dv7.COL['자리에 아무것도 없음']='#ff4d4d'
        a,b,c,r,box=dv7.door_geom(x,L,C,A); vb=(box[0]-80,box[1]-80,box[2]+80,box[3]+80); dv7.draw_view(ax,L,C,vb,[]); _,labs=dv7.draw_door(ax,x,L,C,A,num='%d'%(9+im),k0=kk); kk+=len(labs)
        for o in x['ob']: o['v']=o.pop('v_keep')
        ax.set_xlim(vb[0],vb[2]); ax.set_ylim(vb[1],vb[3]); ax.set_aspect('equal')
        ax.set_title('%s\n%s %dx%d'%(D[n]['meta']['name'][:26],x['pn'] or '품번 없음',x['w'],x['h']),color='w',fontsize=10)
        for l,o in labs: lab.append((l,D[n]['meta']['name'],x['pn'] or '',x['w'],x['h'],'다름',sigtxt(o['sig'])))
    fig.suptitle('확인 %d  도어타공도와 다른 타공 (빨간 번호)'%(9+im),color='w',fontsize=14)
    fig.text(0.01,0.012,'흰선: 도어타공도(FRONT/REAR VIEW)   파란선: 도어 전개도의 타공   초록: 일치   노랑: 기호로 그려짐   회색: 원래 안 그리는 종류(명판홀·손잡이·팬 포함)   빨강+번호: 다름',color='#c9d1d9',fontsize=9)
    fig.savefig('%s/확인_%d_도어.png'%(out,9+im),dpi=100,facecolor=BG,bbox_inches='tight'); plt.close(fig)
with open(out+'/확인_9_10_번호_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['번호','도면','품번','길이','폭','표시','타공 구성']); w.writerows(lab)
print(len(F),len(pick),lab)
