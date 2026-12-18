import sys,math,pickle,json,re,collections
sys.path.insert(0,'/tmp/full'); import ext,ext2
def run(p):
    raw=open(p,encoding='utf-8',errors='replace').read(); raw=re.sub(r'(?<=[\[,: ])-?(?:nan|inf)(?=[ ,\]])','0',raw); d=json.loads(raw)
    names={o['handle'][-1]:str(o.get('name','')) for o in d['OBJECTS'] if o.get('object')=='BLOCK_HEADER'}
    del d,raw
    msp,blocks=ext.load(p); out=[]; cache={}
    for e in blocks[msp]:
        if e['entity']!='INSERT': continue
        try:
            h=e['block_header'][-1]
            if h not in cache:
                pr=[]
                for c in blocks.get(h,[]): ext2.emit(pr,c,blocks,ext2.I,1,h)
                nc=sum(1 for q in pr if q[0]=='C'); cache[h]=(len(pr),nc)
            P=ext.epts(e,blocks)
            if not P: continue
            xs=[q[0] for q in P]; ys=[q[1] for q in P]
            out.append((names.get(h,''),e['ins_pt'][0],e['ins_pt'][1],e.get('rotation',0),tuple(e.get('scale',[1,1,1])[:2]),min(xs),min(ys),max(xs),max(ys),cache[h][0],cache[h][1],h))
        except Exception: pass
    return out
if __name__=='__main__':
    n=sys.argv[1]; r=run('/tmp/full/js/%s.json'%n); pickle.dump(r,open('/tmp/full/ins/%s.pkl'%n,'wb'))
