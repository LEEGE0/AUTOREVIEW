import pickle,collections,numpy as np,io,contextlib,csv,os
with contextlib.redirect_stdout(io.StringIO()):
    import doorpick as dp
from door import D,ROT
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name()
picks=pickle.load(open('res/doorpick3.pkl','rb')); pr=pickle.load(open('res/doorpick5.pkl','rb')); KEYS2,R=pickle.load(open('res/doorpick.pkl','rb'))
OUT='/mnt/project-files/외형도_도어위치_정답없이_v11/'; os.makedirs(OUT,exist_ok=True)
with open(OUT+'외형도에서_고른_형상_목록.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['도면','품번','두께','가로','세로','형상 타공수','외형도와 맞은 타공수','같은 형상이 있는 다른 도면 수','신뢰점수','채택(0.5 이상)','실제 부품과 일치'])
    for p,s in sorted(zip(picks,pr),key=lambda x:(x[0]['doc'],-x[1])):
        w.writerow([D[p['doc']]['meta']['name'],p['pn'] or '(품번 없음)',p['t'],round(p['w'],1),round(p['h'],1),p['nh'],p['v'],p['nd'],round(float(s),2),'O' if s>=0.5 else '','O' if p['ok'] else 'X'])
# example: doc with most confident correct picks
cnt=collections.Counter(p['doc'] for p,s in zip(picks,pr) if s>=0.5 and p['ok']); n=cnt.most_common(1)[0][0]
A=[a for a in dp.X if a[0]==n][0][1]; P=pickle.load(open('prim/%s.pkl'%n,'rb'))
sel=[(p,s) for p,s in zip(picks,pr) if p['doc']==n and s>=0.5]
x0=min(p['r'][0] for p,_ in sel)-300; y0=min(p['r'][1] for p,_ in sel)-300; x1=max(p['r'][2] for p,_ in sel)+300; y1=max(p['r'][3] for p,_ in sel)+300
fig,ax=plt.subplots(figsize=(18,18*(y1-y0)/(x1-x0)+1),facecolor='#0f141a'); ax.set_facecolor('#0f141a')
for q in P:
    if q[0]=='L' and x0<=q[1]<=x1 and y0<=q[2]<=y1: ax.plot([q[1],q[3]],[q[2],q[4]],color='#9aa3ad',lw=0.4)
    if q[0]=='C' and x0<=q[1]<=x1 and y0<=q[2]<=y1: ax.add_patch(plt.Circle((q[1],q[2]),q[3],fill=False,color='#9aa3ad',lw=0.4))
info={(ki):(ri,t) for ki,v,nh,ri,t in R[n]}
for p,s in sel:
    r=p['r']; col='#40d080' if p['ok'] else '#ff5050'
    ax.add_patch(plt.Rectangle((r[0],r[1]),r[2]-r[0],r[3]-r[1],fill=False,color=col,lw=1.6))
    q=dp.LIB[dp.KEYS[p['ki']]]['q']; ri,t=info[p['ki']]; Q=q['H'][:,:2].astype(float)@ROT[ri].T+np.array(t)
    for (a,b),d in zip(Q,q['H'][:,2]): ax.add_patch(plt.Circle((a,b),max(float(d)/2,4),fill=False,color=col,lw=1.2))
    ax.text(r[0],r[3]+25,'%s %sT %dx%d  타공 %d/%d 일치  점수 %.2f'%(p['pn'] or '품번 없음',p['t'],round(p['w']),round(p['h']),p['v'],p['nh'],s),color=col,fontsize=9)
ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_aspect('equal'); ax.axis('off')
ax.set_title('%s : 외형도(회색) 위에 과거 도면의 형상을 정답 없이 찾아 얹은 결과 (녹색 = 실제 부품과 일치, 빨강 = 불일치)'%D[n]['meta']['name'],color='white',fontsize=12)
fig.savefig(OUT+'예시_외형도에_얹은_형상.png',dpi=110,bbox_inches='tight',facecolor=fig.get_facecolor()); print(n,D[n]['meta']['name'],len(sel))
with open(OUT+'요약표.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['항목','값'])
    for a in [('[앞 단계 v9 수정] 외형도에 실제와 같게 그려진 부품 (전개도 자기 자신과 맞춰진 것 제외)',"555개 / 166개 도면 (기존 보고 931개는 오류)"),('[v9 수정] 그중 모든 타공이 일치',"173개 (기존 보고 564개)"),('[v9 수정] 안쪽 타공 / 가장자리 타공이 외형도에 있는 비율',"86.3% / 32.1% (기존 88.4% / 61.4%)"),('[v9 수정] 외형도에서 읽은 타공 정밀도 / 재현율',"81.3% / 78.0% (기존 82.1% / 84.2%)"),('[v9 수정] 외형도만으로 모든 타공을 맞힌 부품',"17.4% (기존 43.4%)"),('같은 형상이 다른 도면에도 있는 부품 (상한)',"555개 중 338개 (60.9%)"),('정답 없이 찾아낸 부품 (크기와 모든 타공 일치, 신뢰점수 0.5 이상)',"217개 (39.1%)"),('채택한 형상 수 / 그중 실제와 일치',"249개 / 213개 (85.5%)"),('신뢰점수 0.9 이상만 채택 시',"172개 중 158개 일치 (91.9%), 부품 160개"),('걸러내기 전 전체 후보',"1159개 중 264개 일치 (22.8%)"),('채택 형상이 하나 이상 나온 도면 수',96)]: w.writerow(a)
