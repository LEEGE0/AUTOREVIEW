# v27 (shape identity, 품번 only shown as a hint): marked review sheet per drawing. Left: where the marked parts are; right: each marked part with the differing holes circled, or its EA against the other drawings.
import pickle,collections,csv,sys,os,textwrap,re,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import kfont,id1,id3
from id1 import D,docs,IT,SC,PN,KEY,TYPE
BG='#0d1117'; RED='#ff4d4d'; nm=lambda n:D[n]['meta']['name']
RAWPN={}
def pid(k): return ((PN[k].replace('KIKI-','KI-') if PN[k] else '품번 없음')+' %gT %gx%g'%(IT[k][2],round(IT[k][3]['w'],1),round(IT[k][3]['h'],1)))
_up=collections.defaultdict(collections.Counter)
for pn in PN:
    if pn: _up[id3.npn(pn)][pn.replace('KIKI-','KI-')]+=1
def oddlines(a,b):
    """lines of part a (and of the same part elsewhere, b) without a counterpart, in the best of the 4 flips"""
    from scipy.spatial import cKDTree
    import gm
    best=None; A=np.array(a['L'],float).reshape(-1,4)
    for fx in (0,1):
        for fy in (0,1):
            B=np.array(gm.flip(b,fx,fy)['L'],float).reshape(-1,4)
            if not len(A) or not len(B): continue
            u=A[cKDTree(B).query(A,p=np.inf)[0]>1]; v=B[cKDTree(A).query(B,p=np.inf)[0]>1]
            if best is None or len(u)+len(v)<best[0]: best=(len(u)+len(v),np.vstack([u,v]))
    return best[1] if best else []
def collect():
    out=[]; R=pickle.load(open('res/id2.pkl','rb')); O,M,X=pickle.load(open('res/id3.pkl','rb'))
    mk=lambda kind,lv,ks,why,**e:dict(dict(doc=IT[ks[0]][0],kind=kind,lv=lv,id=pid(ks[0]),pis=[IT[k][1] for k in ks],g=IT[ks[0]][3],ot=[],op=[],why=why),**e)
    for r in R:
        if r['lv']: out.append(mk(r['st'],r['lv'],[r['k']],r['why'],ot=r['ot'],op=r['op'],ol=oddlines(IT[r['k']][3],IT[r['near']][3]) if r['st']=='외형' and r['lv']==2 else []))
    for o in O:
        if o['v'] in('강','약'):
            L=id3.RAW[o['doc']][o['s']]; lab=[str(q) for _,q in L]; out.append(mk('수량',2 if o['v']=='강' else 1,[k for k,_ in L],'이 도면 %dEA%s  /  다른 도면 기준 %dEA'%(o['q'],' ('+'+'.join(lab)+')' if len(lab)>1 else '',o['pred']),q=o['q'],pred=o['pred']))
    for k,x,c,_ in X: out.append(mk('품번',2 if c>=5 else 1,[k],'모양·크기가 같은 부품이 다른 도면 %d장에서는 %s'%(c,_up[x].most_common(1)[0][0])))
    for n,s,f,b in M:
        k=next(k for k in range(len(IT)) if SC[k]==s); out.append(dict(doc=n,kind='빠짐',lv=1,id=pid(k),pis=[],g=IT[k][3],ot=[],op=[],why='이 도면에 없음. 함께 쓰이는 부품 %d종은 있음'%b))
    mg={}
    for m in out:
        k=(m['doc'],m['kind'],m['id'],m['why'])
        if k in mg: mg[k]['pis']+=m['pis']
        else: mg[k]=m
    return list(mg.values()),collections.Counter(TYPE)
def sheet(n,ms,path):
    """ms: marks to draw (강 shape marks and every 수량/빠짐)"""
    col=3; rows=max(2,-(-len(ms)//col)); f=plt.figure(figsize=(8+5.2*col,3.7*rows+1.2),facecolor=BG); gs=f.add_gridspec(rows,col+2,wspace=.12,hspace=.75,left=.01,right=.99,top=1-.9/(3.7*rows+1.2),bottom=.7/(3.7*rows+1.2))
    ax=f.add_subplot(gs[:,:2]); ax.set_facecolor(BG); ax.axis('off'); B=[(i,p['bb']) for i,p in enumerate(D[n]['parts']) if p.get('bb')]
    ax.add_collection(LineCollection([[(b[0],b[1]),(b[2],b[1]),(b[2],b[3]),(b[0],b[3]),(b[0],b[1])] for _,b in B],colors='#56606c',linewidths=.6)); bb=dict(B); W=max(b[2] for _,b in B)-min(b[0] for _,b in B)
    for j,m in enumerate(ms,1):
        for i in m['pis']:
            b=bb[i]; ax.add_patch(plt.Rectangle(b[:2],b[2]-b[0],b[3]-b[1],fill=False,ec=RED,lw=1.6)); ax.text((b[0]+b[2])/2,(b[1]+b[3])/2,str(j),color='#ffd166',fontsize=12,weight='bold',ha='center',va='center')
    ax.autoscale_view(); ax.set_aspect('equal'); ax.set_title('표시된 부품 위치 (번호는 오른쪽과 같음)',color='#c9d1d9',fontsize=11)
    for j,m in enumerate(ms):
        ax=f.add_subplot(gs[j//col,2+j%col]); ax.set_facecolor(BG); ax.axis('off'); g=m['g']
        if g:
            ax.add_collection(LineCollection([[(a,b),(c,d)] for a,b,c,d in g['L']],colors='#8b98a8',linewidths=.8)); s=max(g['w'],g['h'])*.012
            for x,y,d in g['C']: ax.add_patch(plt.Circle((x,y),d/2,fill=False,color='#c8d0d8',lw=.8))
            if len(m.get('ol',[])): ax.add_collection(LineCollection([[(a,b),(c,d)] for a,b,c,d in m['ol']],colors=RED,linewidths=2))
            for x,y,d in list(m['ot'])+list(m['op']): ax.add_patch(plt.Circle((x,y),d/2+s,fill=False,color=RED,lw=1.6))
            e=.04*g['w']+5; ax.set_xlim(-e,g['w']+e); ax.set_ylim(-e,g['h']+e); ax.set_aspect('equal')
        ax.set_title('%d  [%s] %s'%(j+1,m['kind'],m['id']),color='#ffd166',fontsize=13,loc='left')
        ax.text(0,-.04,'\n'.join(textwrap.wrap(m['why'],40)),transform=ax.transAxes,color='#ff8a8a',fontsize=11,va='top')
    f.suptitle('%s   표시 %d건'%(nm(n),len(ms)),color='w',fontsize=15,y=1-.25/(3.7*rows+1.2)); f.text(.01,.01,'빨간 원·선: 다른 도면의 같은 부품과 다른 타공·외형선   [수량]: EA가 다른 도면과 다름   [품번]: 모양은 다른 품번의 부품   도어·바닥판·천장판은 검사하지 않음',color='#c9d1d9',fontsize=10)
    f.savefig(path,dpi=80,facecolor=BG); plt.close(f)
def job(a): sheet(*a); return a[2]
if __name__=='__main__':
    O=sys.argv[1]+'/'; os.makedirs(O+'도면별_표시그림',exist_ok=True); M,c=collect(); print(dict(c))
    ty=collections.Counter((m['kind'],m['lv']) for m in M); print(ty); by=collections.defaultdict(list)
    for m in M:
        if m['lv']==2 or m['kind'] in('수량','빠짐','품번'): by[m['doc']].append(m)
    print('sheets',len(by),'marks',sum(map(len,by.values())),'per drawing %.2f'%(sum(map(len,by.values()))/len(docs)),'max',max(map(len,by.values())))
    J=[(n,sorted(v,key=lambda m:(['품번','빠짐','수량','타공','외형'].index(m['kind']),-m['lv'])),O+'도면별_표시그림/%s.png'%re.sub(r'[\\/:*?"<>|]','_',nm(n)).strip()) for n,v in by.items()]
    if len(sys.argv)>2: J=[j for j in J if any(s in nm(j[0]) for s in sys.argv[2:])]
    from multiprocessing import Pool
    with Pool(4) as p: P=p.map(job,J,chunksize=1)
    print(len(P),len(set(P)))
    with open(O+'도면별_표시목록.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['도면','검사','강약','부품','개소','이 도면 수량','다른 도면 기준 수량','이유','그림에 표시'])
        for m in sorted(M,key=lambda m:(nm(m['doc']),-m['lv'],m['kind'])): w.writerow([nm(m['doc']),m['kind'],'강' if m['lv']==2 else '약',m['id'],len(m['pis']),m.get('q',''),m.get('pred',''),m['why'],'O' if m['lv']==2 or m['kind'] in('수량','빠짐','품번') else ''])
    from PIL import Image
    I=[Image.open(p).convert('RGB') for p in sorted(P)]; I[0].save(O+'도면별_표시그림.pdf',save_all=True,append_images=I[1:],resolution=80)
