import sys,math,pickle
sys.path.insert(0,'/tmp/full'); import ext
def tf(M,x,y): return (M[0]*x+M[1]*y+M[2], M[3]*x+M[4]*y+M[5])
def mul(M,N): # M after N
    return (M[0]*N[0]+M[1]*N[3], M[0]*N[1]+M[1]*N[4], M[0]*N[2]+M[1]*N[5]+M[2],
            M[3]*N[0]+M[4]*N[3], M[3]*N[1]+M[4]*N[4], M[3]*N[2]+M[4]*N[5]+M[5])
I=(1,0,0,0,1,0)
def arc(out,M,c,r,a0,a1,src):
    det=M[0]*M[4]-M[1]*M[3]; s=math.sqrt(abs(det))
    p0=tf(M,c[0]+r*math.cos(a0),c[1]+r*math.sin(a0)); p1=tf(M,c[0]+r*math.cos(a1),c[1]+r*math.sin(a1)); cc=tf(M,c[0],c[1])
    if det<0: p0,p1=p1,p0
    out.append(('A',cc[0],cc[1],r*s,math.atan2(p0[1]-cc[1],p0[0]-cc[0]),math.atan2(p1[1]-cc[1],p1[0]-cc[0]),src))
def emit(out,e,blocks,M,depth,src):
    t=e['entity']
    try:
        if e.get('invisible'): return
        if t=='LINE':
            a=tf(M,*e['start'][:2]); b=tf(M,*e['end'][:2]); out.append(('L',a[0],a[1],b[0],b[1],src))
        elif t=='CIRCLE':
            c=tf(M,*e['center'][:2]); s=math.sqrt(abs(M[0]*M[4]-M[1]*M[3])); out.append(('C',c[0],c[1],e['radius']*s,src))
        elif t=='ARC': arc(out,M,e['center'],e['radius'],e['start_angle'],e['end_angle'],src)
        elif t=='ELLIPSE':
            c=tf(M,*e['center'][:2]); ax=e['sm_axis']; a=math.hypot(ax[0],ax[1]); s=math.sqrt(abs(M[0]*M[4]-M[1]*M[3]))
            out.append(('C',c[0],c[1],a*s*(1+e.get('axis_ratio',1))/2,src))
        elif t=='LWPOLYLINE':
            P=e['points']; B=e.get('bulges') or []; n=len(P); closed=bool(e.get('flag',0)&512)
            for i in range(n if closed else n-1):
                p=P[i]; q=P[(i+1)%n]; bu=B[i] if i<len(B) else 0
                if abs(bu)<1e-9:
                    a=tf(M,p[0],p[1]); b=tf(M,q[0],q[1]); out.append(('L',a[0],a[1],b[0],b[1],src))
                else:
                    dx,dy=q[0]-p[0],q[1]-p[1]; d=math.hypot(dx,dy)
                    if d<1e-9: continue
                    r=d*(1+bu*bu)/(4*abs(bu)); h=(d/2)*(1-bu*bu)/(2*bu)
                    cx=(p[0]+q[0])/2-dy/d*h; cy=(p[1]+q[1])/2+dx/d*h
                    a0=math.atan2(p[1]-cy,p[0]-cx); a1=math.atan2(q[1]-cy,q[0]-cx)
                    if bu<0: a0,a1=a1,a0
                    arc(out,M,(cx,cy),r,a0,a1,src)
        elif t=='INSERT' and depth<6:
            sx,sy=e.get('scale',[1,1,1])[:2]; a=e.get('rotation',0); ca,sa=math.cos(a),math.sin(a); ix,iy=e['ins_pt'][:2]
            N=(ca*sx,-sa*sy,ix,sa*sx,ca*sy,iy); M2=mul(M,N); h=e['block_header'][-1]
            for c in blocks.get(h,[]): emit(out,c,blocks,M2,depth+1,h if src==0 else src)
    except Exception: pass
def run(p):
    msp,blocks=ext.load(p); out=[]
    for e in blocks[msp]: emit(out,e,blocks,I,0,0)
    return out
if __name__=='__main__':
    n=sys.argv[1]; r=run('/tmp/full/js/%s.json'%n); pickle.dump(r,open('/tmp/full/prim/%s.pkl'%n,'wb')); print(n,len(r))
