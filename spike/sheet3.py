import pickle,ezdxf,collections,sys,math,random,itertools
sys.path.insert(0,'/tmp/full'); import gm,hp,mate
H=sys.argv[1]; TAG=sys.argv[2]
D=pickle.load(open('res/docs3.pkl','rb')); G=pickle.load(open('res/geo.pkl','rb')); occ=pickle.load(open('res/gocc.pkl','rb'))
A=pickle.load(open('nn/result.pkl','rb')); E=pickle.load(open('res/e2e.pkl','rb'))
meta=D[H]['meta']; eh=collections.defaultdict(list)
for r in E:
    if r['doc']==H: eh[r['pn']].append(r)
def find(pn,g): return next((r for r in eh[pn] if abs(r['true'][0]-g['w'])<=0.11 and abs(r['true'][1]-g['h'])<=0.11),None)
rng=random.Random(5); out=[]; seen=collections.Counter(); nopn=sum(1 for p in D[H]['parts'] if p.get('L') and not p.get('pn'))
for p,g in zip(D[H]['parts'],G[H]):
    if not g: continue
    pn=p['pn']; g=hp.canon(g); j=seen[pn]; seen[pn]+=1
    e=find(pn,g)
    train=[(n,D[n]['meta']['date'],hp.canon(t)) for n,t in occ[pn] if n!=H]
    o=dict(pn=pn,t=p['t'],g=g,pred=None,v='R',sz=None,hole=None,line=None,why='')
    if e is None or not train: o['why']='과거 도면에 없음'; out.append(o); continue
    a=A[e['ai']]
    assert abs(a['true'][0]-g['w'])<1 and abs(a['true'][1]-g['h'])<1,(a['true'],g['w'],g['h'])
    if not a['nn_pred']: o['why']='후보 없음'; out.append(o); continue
    pl,pw=a['nn_pred']; o['sz']=bool(a['nn_ok']); o['v']=e['v']
    if o['sz'] and e['tdoc']:
        c=[t for n,dt,t in train if n==e['tdoc'] and hp.same(t,g)]; pred=c[0]; o['why']='같은 크기 과거 도면에서 선택'
    else:
        pred,case,cons,nt,sh=hp.predict(pl,pw,train,rng); o['why']='같은 크기 선택' if case=='same' else '크기에 맞춰 늘이고 줄임'
    best=None
    for fx in (0,1):
        for fy in (0,1):
            q=gm.flip(pred,fx,fy); r=gm.cmp1(q,g) if o['sz'] else (False,False,0,0)
            if best is None or (r[0]+r[1],r[2]+r[3])>best[0]: best=((r[0]+r[1],r[2]+r[3]),q,r)
    o['pred']=best[1]; o['hole']=bool(best[2][0]) and o['sz']; o['line']=bool(best[2][1]) and o['sz']
    out.append(o)
# mating check on predicted set
SP=pickle.load(open('res/sp.pkl','rb')); within=collections.Counter(); tot=collections.Counter()
for n,sp in SP.items():
    if n==H: continue
    ks=sorted(k for k in sp if sp[k])
    for a_,b_ in itertools.combinations(ks,2): tot[a_,b_]+=1; within[a_,b_]+=mate.share(sp[a_],sp[b_])
INV={k for k,t in tot.items() if t>=8 and within[k]/t>=0.97}
spp={}
for o in out:
    if o['pred']: spp.setdefault(o['pn'],set()).update(mate.spac(o['pred']))
chk=[(a_,b_,mate.share(spp[a_],spp[b_])) for (a_,b_) in INV if spp.get(a_) and spp.get(b_)]
viol=[c for c in chk if not c[2]]
spa=SP[H]; chk_a=[(a_,b_) for (a_,b_) in INV if spa.get(a_) and spa.get(b_)]; viol_a=[c for c in chk_a if not mate.share(spa[c[0]],spa[c[1]])]
print('mate checks pred',len(chk),'viol',viol,'actual',len(chk_a),viol_a)
order={'G':0,'W':1,'R':2}
out.sort(key=lambda o:(order[o['v']],o['pred'] is None,-o['g']['w']))
allok=lambda o:bool(o['sz'] and o['hole'] and o['line'])
st={v:(sum(1 for o in out if o['v']==v and o['pred']),sum(1 for o in out if o['v']==v and o['pred'] and o['sz']),sum(1 for o in out if o['v']==v and o['pred'] and o['hole']),sum(1 for o in out if o['v']==v and o['pred'] and allok(o))) for v in 'GWR'}
nop=sum(1 for o in out if not o['pred']); print(st,'nopred',nop,'nopn',nopn,'total',len(out))
pickle.dump((st,nop,nopn,len(chk),viol,len(chk_a),viol_a,[{k:v for k,v in o.items() if k not in('g','pred')} for o in out]),open('res3/hold3_%s.pkl'%TAG,'wb'))
COL={'G':3,'W':7,'R':1}; NAME={'G':'자동생성가능','W':'규칙유력','R':'규칙불충분'}; LC={'자동생성가능':3,'규칙유력':7,'규칙불충분':1,'실제형상':8,'표제':7}
doc=ezdxf.new('R2010'); doc.header['$INSUNITS']=4; doc.styles.new('KOR',dxfattribs={'font':'malgun.ttf'})
for k in 'GWR': doc.layers.add(NAME[k],color=COL[k])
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
SW=14000; TH=38; GAP=200; y0=0
text('가리고 맞히기 결과 (타공·외형 포함): %s (%s)'%(meta['name'],meta['month']),0,y0,120,'표제'); y0-=170
text('이 공정을 학습에서 빼고 나머지 도면만으로 크기, 타공, 외형을 예측함. 색 선 = 예측, 회색 선 = 실제 도면(겹쳐 그림). 회색이나 색 선이 따로 보이는 곳이 틀린 곳.',0,y0,55,'표제'); y0-=100
text('크기는 0.5mm, 타공과 외형은 1mm 이내면 O. 체결 검사: 과거 도면에서 항상 같은 구멍 간격을 공유하던 부품 쌍 %d개 확인, 어긋남 %d개 (실제 도면은 %d쌍 중 %d개).'%(len(chk),len(viol),len(chk_a),len(viol_a)),0,y0,55,'표제'); y0-=100
xx=0
for v in 'GWR':
    n,s,h,a=st[v]; text('%s %d개: 크기 적중 %d, 타공까지 %d, 외형까지 전부 %d'%({'G':'녹색 자동생성가능','W':'흰색 규칙유력','R':'빨강 규칙불충분'}[v],n,s,h,a),xx,y0,62,NAME[v]); xx+=4300
y0-=110; text('예측 불가(과거 도면에 없는 품번) %d개는 빨강 끝에 실제 형상만 회색으로 표시. 품번이 없는 부품 %d개는 대상에서 제외.'%(nop,nopn),0,y0,55,'표제')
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
    else:
        text('예측 불가: %s (실제 %gx%g)'%(o['why'],g['w'],g['h']),x,ty,TH,lay)
    x+=cw+GAP; rowh=max(rowh,ch)
doc.saveas('res3/sheet3_%s.dxf'%TAG)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
fp='/usr/local/lib/python3.13/site-packages/koreanize_matplotlib/fonts/NanumGothic.ttf'; fm.fontManager.addfont(fp); plt.rcParams['font.family']=fm.FontProperties(fname=fp).get_name()
C={3:'#30e030',7:'#ffffff',1:'#ff4040',8:'#8a8a8a',6:'#ff60ff'}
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
for c in (8,1,7,3):
    if segs[c]: ax.add_collection(LineCollection(segs[c],colors=C[c],linewidths=1.6 if c==8 else 0.7))
for i in items:
    if i[0]=='t': _,s,x,y,h,c=i; ax.text(x,y,s,color=C[c],fontsize=h*ppu*0.95,va='baseline',ha='left')
fig.savefig('res3/sheet3_%s.png'%TAG,dpi=140,facecolor=fig.get_facecolor()); print(x1-x0,yt-yb)
