import pickle,ezdxf,collections
H,meta,out,seed=pickle.load(open('/tmp/full/res/hold.pkl','rb'))
order={'G':0,'W':1,'R':2}
out.sort(key=lambda o:(order[o['verdict']],o['pl'] is None,-(o['p']['L'])))
COL={'G':3,'W':7,'R':1}; NAME={'G':'자동생성가능','W':'규칙유력','R':'규칙불충분'}
doc=ezdxf.new('R2010'); doc.header['$INSUNITS']=4
doc.styles.new('KOR',dxfattribs={'font':'malgun.ttf'})
for k in 'GWR': doc.layers.add(NAME[k],color=COL[k])
doc.layers.add('실제치수',color=8); doc.layers.add('표제',color=7)
doc.linetypes.add('DASH2',pattern=[30,20,-10])
msp=doc.modelspace(); items=[]  # for png: (kind,...)
def text(s,x,y,h,layer,color=None):
    a={'height':h,'style':'KOR','layer':layer}
    if color: a['color']=color
    msp.add_text(s,dxfattribs=a).set_placement((x,y)); items.append(('t',s,x,y,h,color or {'자동생성가능':3,'규칙유력':7,'규칙불충분':1,'실제치수':8,'표제':7}[layer]))
def rect(x,y,w,h,layer,dash=False):
    a={'layer':layer}
    if dash: a['linetype']='DASH2'
    msp.add_lwpolyline([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],close=True,dxfattribs=a); items.append(('r',x,y,w,h,{'자동생성가능':3,'규칙유력':7,'규칙불충분':1,'실제치수':8,'표제':7}[layer],dash))
SW=14000; TH=38; GAP=180; x=0; y=0; rowh=0
cnt=collections.Counter((o['verdict'],o['hit']) for o in out)
def n(v,h=None): return sum(c for (a,b),c in cnt.items() if a==v and (h is None or b is h))
y0=0
text('가리고 맞히기 결과: %s (%s)'%(meta['name'],meta['month']),0,y0,120,'표제'); y0-=170
text('이 공정을 학습에서 빼고, 나머지 275건으로 찾은 규칙만으로 부품 전개 크기(긴변x짧은변)를 예측함. 무작위 추출 seed=%d'%seed,0,y0,55,'표제'); y0-=100
text('색 실선 = 예측 크기, 회색 점선 = 실제 도면 크기. O = 예측 적중(0.5mm 이내), X = 빗나감. 형상과 구멍은 아직 예측하지 않음(크기만).',0,y0,55,'표제'); y0-=100
text('녹색 자동생성가능 %d개 (적중 %d)'%(n('G'),n('G',True)),0,y0,70,'자동생성가능')
text('흰색 규칙유력 %d개 (적중 %d)'%(n('W'),n('W',True)),3200,y0,70,'규칙유력')
text('빨강 규칙불충분 %d개 (예측 시도 %d 중 적중 %d, 예측 불가 %d)'%(n('R'),n('R',True)+n('R',False),n('R',True),n('R',None)),6200,y0,70,'규칙불충분')
y=y0-250; cur=None
for o in out:
    p=o['p']; L,W=p['L'],p['W']; pl,pw=o['pl'],o['pw']
    if o['verdict']!=cur:
        if cur is not None: y-=rowh+GAP+200
        cur=o['verdict']; x=0; rowh=0
        text('■ '+NAME[cur],0,y,90,NAME[cur]); y-=160
    cw=max(L,pl or 0,820); ch=max(W,pw or 0)+4*(TH+18)+30
    if x+cw>SW: x=0; y-=rowh+GAP; rowh=0
    top=y; by=top-max(W,pw or 0)
    lay=NAME[o['verdict']]
    if pl is not None and pw is not None:
        rect(x,by,pl,pw,lay); rect(x,by,L,W,'실제치수',dash=True)
    else:
        rect(x,by,L,W,lay)
    ty=by-TH-22
    text('%s  %gT'%(p['pn'] or '(품번 없음)',p['t']),x,ty,TH,lay); ty-=TH+18
    if pl is not None and pw is not None:
        text('예측 %gx%g  [%s / %s]'%(pl,pw,o['rl'],o['rw']),x,ty,TH,lay); ty-=TH+18
        text('실제 %gx%g  %s'%(L,W,'O 적중' if o['hit'] else 'X 빗나감'),x,ty,TH,lay,color=(None if o['hit'] else 6)); ty-=TH+18
    else:
        text('예측 불가: %s'%o['why'],x,ty,TH,lay); ty-=TH+18
        text('실제 %gx%g'%(L,W),x,ty,TH,lay); ty-=TH+18
    if pl is not None: text(o['why'],x,ty,TH*0.8,'실제치수')
    x+=cw+GAP; rowh=max(rowh,ch)
doc.saveas('/tmp/full/res2/sheet.dxf')
pickle.dump(items,open('/tmp/full/res/items.pkl','wb'))
# PNG
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fp='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
C={3:'#30e030',7:'#ffffff',1:'#ff4040',8:'#9a9a9a',6:'#ff60ff'}
xs=[i[1] for i in items if i[0]=='r']+[i[1]+i[3] for i in items if i[0]=='r']; ys=[i[2] for i in items if i[0]=='r']
x0,x1=-200,max(max(xs),SW)+200; yb,yt=min(ys)-400,300
Wd=30; fig=plt.figure(figsize=(Wd,Wd*(yt-yb)/(x1-x0)),facecolor='#101418'); ax=fig.add_axes([0,0,1,1]); ax.set_facecolor('#101418')
ax.set_xlim(x0,x1); ax.set_ylim(yb,yt); ax.axis('off')
ppu=Wd*72/(x1-x0)
for i in items:
    if i[0]=='r':
        _,x,y,w,h,c,d=i; ax.add_patch(plt.Rectangle((x,y),w,h,fill=False,ec=C[c],lw=1.0 if not d else 0.8,ls='--' if d else '-'))
    else:
        _,s,x,y,h,c=i; ax.text(x,y,s,color=C[c],fontsize=h*ppu*0.95,va='baseline',ha='left')
fig.savefig('/tmp/full/res2/sheet.png',dpi=130,facecolor=fig.get_facecolor()); print(x1-x0,yt-yb)
