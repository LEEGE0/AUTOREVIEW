import json,sys,re,math,collections,pickle
def load(p):
    raw=open(p,encoding='utf-8',errors='replace').read(); raw=re.sub(r'(?<=[\[,: ])-?(?:nan|inf)(?=[ ,\]])','0',raw); d=json.loads(raw)
    O=d['OBJECTS']; msp=None; blocks=collections.defaultdict(list)
    for o in O:
        if o.get('object')=='BLOCK_HEADER' and str(o.get('name','')).lower()=='*model_space': msp=o['handle'][-1]
    for o in O:
        if 'entity' in o:
            if o.get('entmode')==2: blocks[msp].append(o)
            elif o.get('ownerhandle'): blocks[o['ownerhandle'][-1]].append(o)
    return msp,blocks
def arcbb(c,r,a0,a1):
    pts=[(c[0]+r*math.cos(a),c[1]+r*math.sin(a)) for a in (a0,a1)]
    if a1<a0: a1+=2*math.pi
    k=math.ceil(a0/(math.pi/2))
    while k*math.pi/2<a1: a=k*math.pi/2; pts.append((c[0]+r*math.cos(a),c[1]+r*math.sin(a))); k+=1
    return pts
memo={}
def bpts(h,blocks,depth=0):
    if h in memo: return memo[h]
    memo[h]=None; P=[]
    for e in blocks.get(h,[]):
        P+=epts(e,blocks,depth+1)
    if P:
        xs=[p[0] for p in P]; ys=[p[1] for p in P]; r=[(min(xs),min(ys)),(max(xs),min(ys)),(max(xs),max(ys)),(min(xs),max(ys))]
    else: r=None
    memo[h]=r; return r
def epts(e,blocks,depth=0):
    t=e['entity']
    try:
        if t=='LINE': return [e['start'][:2],e['end'][:2]]
        if t=='CIRCLE': c,r=e['center'],e['radius']; return [(c[0]-r,c[1]-r),(c[0]+r,c[1]+r)]
        if t=='ARC': return arcbb(e['center'],e['radius'],e['start_angle'],e['end_angle'])
        if t=='LWPOLYLINE': return [p[:2] for p in e['points']]
        if t=='INSERT' and depth<6:
            b=bpts(e['block_header'][-1],blocks,depth)
            if not b: return []
            sx,sy=e.get('scale',[1,1,1])[:2]; a=e.get('rotation',0); ca,sa=math.cos(a),math.sin(a); ix,iy=e['ins_pt'][:2]
            return [(ix+ca*x*sx-sa*y*sy, iy+sa*x*sx+ca*y*sy) for x,y in b]
    except Exception: pass
    return []
def clean(s): 
    s=re.sub(r'\\[fFHCQTWApS][^;]*;','',s); s=re.sub(r'\\[LlOoKk]','',s)
    return s.replace('\\P',' / ').replace('{','').replace('}','').strip()
def run(p):
    msp,blocks=load(p); G=[];T=[];D=[]
    for e in blocks[msp]:
        t=e['entity']
        if t in('TEXT','MTEXT'):
            T.append((e['ins_pt'][0],e['ins_pt'][1],clean(e.get('text_value') or e.get('text') or ''),e.get('height') or e.get('text_height') or 0))
        elif t.startswith('DIMENSION'):
            m=e.get('act_measurement'); 
            a=e.get('xline1_pt') or e.get('def_pt') or [0,0]; b=e.get('xline2_pt') or e.get('def_pt') or [0,0]
            if m: D.append((round(m,1),a[0],a[1],b[0],b[1],e.get('user_text',''),t))
        else:
            P=epts(e,blocks)
            if P:
                xs=[q[0] for q in P]; ys=[q[1] for q in P]
                if max(xs)-min(xs)<1e5 and max(ys)-min(ys)<1e5: G.append((min(xs),min(ys),max(xs),max(ys),t))
    return G,T,D
if __name__=='__main__':
    n=sys.argv[1]; r=run('/tmp/full/js/%s.json'%n); pickle.dump(r,open('/tmp/full/out/%s.pkl'%n,'wb')); print(n,len(r[0]),len(r[1]),len(r[2]))
