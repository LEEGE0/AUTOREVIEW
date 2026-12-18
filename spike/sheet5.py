import pickle,ezdxf,collections,sys,math,random
sys.path.insert(0,'/tmp/full'); import gm,hp
H=sys.argv[1]; TAG=sys.argv[2]
D=pickle.load(open('res/docs3.pkl','rb')); G=pickle.load(open('res/geo.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb')); occ=pickle.load(open('res/gocc.pkl','rb'))
A=pickle.load(open('nn/result.pkl','rb')); E=pickle.load(open('res/e2e2.pkl','rb')); PL=pickle.load(open('res/plist.pkl','rb')); PL0=pickle.load(open('res/plist0.pkl','rb')); rows0,_=pickle.load(open('res/nopn.pkl','rb'))
meta=D[H]['meta']; eh=collections.defaultdict(list)
for r in E:
    if r['doc']==H: eh[r['pn']].append(r)
def find(pn,g): return next((r for r in eh[pn] if abs(r['true'][0]-g['w'])<=0.11 and abs(r['true'][1]-g['h'])<=0.11),None)
predset,score=PL[H]; rng=random.Random(5); out=[]; O='RWG'
def isclv(g): return sum(1 for c in g['C'] if round(c[2],1)==0.5)>=6
def strip(g): return dict(g,C=[c for c in g['C'] if round(c[2],1)!=0.5])
class nopn:
    @staticmethod
    def key(t,g):
        best=None
        for fx in (0,1):
            for fy in (0,1):
                q=gm.flip(g,fx,fy); k=tuple(sorted((round(x),round(y),round(d,1)) for x,y,d in q['C']))
                if best is None or k<best: best=k
        return (t,round(g['w']),round(g['h']),best)
SK=collections.defaultdict(list)
for r in rows0:
    gg=G0[r[0]][r[1]]
    if isclv(gg): SK[nopn.key(r[2][0],strip(gg))].append((r[0],r[1]))
truepn=set(p['pn'] for p in D[H]['parts'] if p.get('pn') and p.get('L'))
fp=sorted(predset-truepn)
for p,g in zip(D[H]['parts'],G[H]):
    if not g: continue
    pn=p['pn']; g=hp.canon(g); o=dict(pn=pn,t=p['t'],g=g,pred=None,v='R',sz=None,hole=None,line=None,why='',kind='pn')
    if pn not in predset: o['why']='부품 목록에서 놓침 (점수 %.2f)'%score.get(pn,0); o['v']='M'; out.append(o); continue
    e=find(pn,g); train=[(n,D[n]['meta']['date'],hp.canon(t)) for n,t in occ[pn] if n!=H]
    if e is None or not train or not A[e['ai']]['nn_pred']: o['why']='크기 근거 없음'; out.append(o); continue
    a=A[e['ai']]; pl,pw=a['nn_pred']; o['sz']=bool(a['nn_ok']); lv='G' if score[pn]>=0.9 else 'W'; o['v']=O[min(O.index(e['v']),O.index(lv))]
    if o['sz'] and e['tdoc']:
        c=[t for n,dt,t in train if n==e['tdoc'] and hp.same(t,g)]; pred=c[0] if c else hp.predict(pl,pw,train,rng)[0]
    else: pred=hp.predict(pl,pw,train,rng)[0]
    best=None; clv=isclv(g); gc=strip(g) if clv else g
    if clv: pred=strip(pred); o['g']=g
    for fx in (0,1):
        for fy in (0,1):
            q=gm.flip(pred,fx,fy); r=gm.cmp1(q,gc) if o['sz'] else (False,False,0,0)
            if best is None or (r[0]+r[1],r[2]+r[3])>best[0]: best=((r[0]+r[1],r[2]+r[3]),q,r)
    o['pred']=best[1]; o['hole']=bool(best[2][0]) and o['sz']; o['line']=bool(best[2][1]) and o['sz']; o['why']='목록 점수 %.2f'%score[pn]
    if clv: o['v']='B' if (o['sz'] and o['hole'] and o['line']) else 'R'; o['why']='클로버 가공 제외하고 비교'
    out.append(o)
# unnamed parts by shape
pred0,score0=PL0[H]; bykey=collections.defaultdict(list)
for r in rows0: bykey[r[2]].append((r[0],r[1]))
mine=[r for r in rows0 if r[0]==H]; truek=set(r[2] for r in mine); fp0=len(pred0-truek)
for r in mine:
    g=hp.canon(G0[H][r[1]]); k=r[2]; o=dict(pn='(품번 없음)',t=k[0],g=g,pred=None,v='M',sz=None,hole=None,line=None,why='',kind='nopn')
    clv=isclv(g); tw=None
    if clv:
        tw=next((x for x in SK[nopn.key(k[0],strip(g))] if x[0]!=H),None)
    if (k in pred0 and not clv) or tw:
        m,i=tw if tw else next(x for x in bykey[k] if x[0]!=H); t=hp.canon(G0[m][i]); best=None; gfull=g
        if clv: t=strip(t); g=strip(g)
        for fx in (0,1):
            for fy in (0,1):
                q=gm.flip(t,fx,fy); c=gm.cmp1(q,g)
                if best is None or (c[0]+c[1],c[2]+c[3])>best[0]: best=((c[0]+c[1],c[2]+c[3]),q,c)
        o.update(pred=best[1],sz=True,hole=bool(best[2][0]),line=bool(best[2][1]),v='W',why='같은 형상을 과거 도면에서 고름 (점수 %.2f)'%score0.get(k,0))
        if clv: o['g']=gfull; o['v']='B' if (o['hole'] and o['line']) else 'R'; o['why']='클로버 가공 제외하고 비교'
    elif clv: o['v']='R'; o['why']='클로버 제외해도 같은 형상이 과거에 없음'
    else: o['why']='목록에서 놓침' if len(set(n for n,_ in bykey[k]))>1 else '이 공정에만 있는 형상'
    out.append(o)
order={'G':0,'W':1,'B':2,'R':3,'M':4}
out.sort(key=lambda o:(order[o['v']],o['kind'],o['pred'] is None,-o['g']['w']))
allok=lambda o:bool(o['pred'] and o['sz'] and o['hole'] and o['line'])
st={v:(sum(1 for o in out if o['v']==v),sum(1 for o in out if o['v']==v and allok(o))) for v in 'GWBRM'}
total=len(out); print(TAG,st,'total',total,'fp named',len(fp),'fp unnamed',fp0,'allok',sum(allok(o) for o in out))
pickle.dump((st,total,fp,fp0),open('res5/st_%s.pkl'%TAG,'wb'))
COL={'G':3,'W':7,'B':5,'R':1,'M':8}; NAME={'G':'자동생성가능','W':'규칙유력','B':'클로버제외일치','R':'규칙불충분','M':'놓친부품'}; LC={'자동생성가능':3,'규칙유력':7,'클로버제외일치':5,'규칙불충분':1,'놓친부품':8,'실제형상':8,'표제':7}
doc=ezdxf.new('R2010'); doc.header['$INSUNITS']=4; doc.styles.new('KOR',dxfattribs={'font':'malgun.ttf'})
for k in 'GWBRM': doc.layers.add(NAME[k],color=COL[k])
doc.layers.add('실제형상',color=8); doc.layers.add('표제',color=7)
msp=doc.modelspace(); items=[]
def text(s,x,y,h,layer,color=None):
    a={'height':h,'style':'KOR','layer':layer}
    if color: a['color']=color
    msp.add_text(s,dxfattribs=a).set_placement((x,y)); items.append(('t',s,x,y,h,color or LC[layer]))
def geom(g,x,y,layer):
    c=LC[layer]
    for x1,y1,x2,y2 in g['L']: msp.add_line((x+x1,y+y1),(x+x2,y+y2),dxfattribs={'layer':layer}); items.append(('l',x+x1,y+y1,x+x2,y+y2,c))
    for cx,cy,d in g['C']: msp.add_circle((x+cx,y+cy),d/2,dxfattribs={'layer':layer}); items.append(('c',x+cx,y+cy,d/2,c))
    for cx,cy,r,a0,a1 in g['A']: msp.add_arc((x+cx,y+cy),r,math.degrees(a0),math.degrees(a1),dxfattribs={'layer':layer}); items.append(('a',x+cx,y+cy,r,a0,a1,c))
SW=16000; TH=38; GAP=200; y0=0
text('조립도만 보고 그리기 결과: %s (%s)'%(meta['name'],meta['month']),0,y0,120,'표제'); y0-=170
text('이 공정을 학습에서 빼고, 조립도의 기기 배치와 치수만으로 부품 목록을 고른 뒤 크기, 타공, 외형을 예측함. 색 선 = 예측, 회색 선 = 실제 도면.',0,y0,55,'표제'); y0-=100
text('전체 부품 %d개 중 크기·타공·외형까지 전부 맞은 것 %d개. 실제 도면에 없는데 잘못 고른 것: 품번 %d개, 품번 없는 형상 %d개. 품번별 개수와 치수 종류는 실제 도면 기준.'%(total,sum(allok(o) for o in out),len(fp),fp0),0,y0,55,'표제'); y0-=100
xx=0
for v,nm in (('G','녹색 자동생성가능'),('W','흰색 규칙유력'),('B','파랑 클로버 제외 일치'),('R','빨강 규칙불충분'),('M','회색 놓친 부품')):
    text('%s %d개%s'%(nm,st[v][0],'' if v=='M' else ' (전부 맞음 %d)'%st[v][1]),xx,y0,62,NAME[v]); xx+=3100
y0-=110; text('파랑 = 클로버 통풍 가공(0.5원 중심점)이 있는 부품. 클로버 가공은 빼고 크기·타공·외형만 비교해 일치한 것. 클로버 영역은 따로 확인 필요. 달랐던 것은 빨강.',0,y0,50,'표제'); y0-=90
if fp: text('잘못 고른 품번: '+', '.join(fp[:25])+(' ...' if len(fp)>25 else ''),0,y0,45,'표제')
y=y0-250; cur=None; x=0; rowh=0
for o in out:
    g=o['g']; pr=o['pred']; w=max(g['w'],pr['w'] if pr else 0); h=max(g['h'],pr['h'] if pr else 0)
    if o['v']!=cur:
        if cur is not None: y-=rowh+GAP+200
        cur=o['v']; x=0; rowh=0; text('■ '+NAME[cur],0,y,90,NAME[cur]); y-=160
    cw=max(w,900); ch=h+4*(TH+18)+30
    if x+cw>SW: x=0; y-=rowh+GAP; rowh=0
    by=y-h; lay=NAME[o['v']]
    geom(g,x,by,'실제형상')
    if pr: geom(pr,x,by,lay)
    ty=by-TH-22; text('%s  %gT'%(o['pn'],o['t']),x,ty,TH,lay); ty-=TH+18
    if pr:
        ox=lambda b:'O' if b else 'X'
        text('예측 %gx%g / 실제 %gx%g'%(pr['w'],pr['h'],g['w'],g['h']),x,ty,TH,lay); ty-=TH+18
        text('크기 %s  타공 %s  외형 %s'%(ox(o['sz']),ox(o['hole']),ox(o['line'])),x,ty,TH,lay,color=(None if allok(o) else 6)); ty-=TH+18
        text(o['why'],x,ty,TH*0.8,'실제형상')
    else: text('%s (실제 %gx%g)'%(o['why'],g['w'],g['h']),x,ty,TH,lay)
    x+=cw+GAP; rowh=max(rowh,ch)
doc.saveas('res5/sheet4_%s.dxf'%TAG)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
fp_='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp_); plt.rcParams['font.family']=fm.FontProperties(fname=fp_).get_name()
C={3:'#30e030',7:'#ffffff',1:'#ff4040',8:'#8a8a8a',6:'#ff60ff',5:'#4090ff'}
segs=collections.defaultdict(list)
for i in items:
    if i[0]=='l': segs[i[5]].append([(i[1],i[2]),(i[3],i[4])])
    elif i[0]=='c':
        _,cx,cy,r,c=i; n=max(8,min(32,int(r*2))); P=[(cx+r*math.cos(2*math.pi*k/n),cy+r*math.sin(2*math.pi*k/n)) for k in range(n+1)]; segs[c]+= [[P[k],P[k+1]] for k in range(n)]
    elif i[0]=='a':
        _,cx,cy,r,a0,a1,c=i
        if a1<a0: a1+=2*math.pi
        P=[(cx+r*math.cos(a0+(a1-a0)*k/8),cy+r*math.sin(a0+(a1-a0)*k/8)) for k in range(9)]; segs[c]+=[[P[k],P[k+1]] for k in range(8)]
allp=[p for s in segs.values() for sg in s for p in sg]
x0,x1=-200,max(max(p[0] for p in allp),SW)+200; yb,yt=min(p[1] for p in allp)-400,300
Wd=34; fig=plt.figure(figsize=(Wd,Wd*(yt-yb)/(x1-x0)),facecolor='#101418'); ax=fig.add_axes([0,0,1,1]); ax.set_facecolor('#101418'); ax.set_xlim(x0,x1); ax.set_ylim(yb,yt); ax.axis('off')
ppu=Wd*72/(x1-x0)
for c in (8,1,7,5,3):
    if segs[c]: ax.add_collection(LineCollection(segs[c],colors=C[c],linewidths=1.6 if c==8 else 0.7))
for i in items:
    if i[0]=='t': _,s,x,y,h,c=i; ax.text(x,y,s,color=C[c],fontsize=h*ppu*0.95,va='baseline',ha='left')
dpi=min(130,int(60000/(Wd*(yt-yb)/(x1-x0)))) ; fig.savefig('res5/sheet4_%s.png'%TAG,dpi=dpi,facecolor=fig.get_facecolor())
