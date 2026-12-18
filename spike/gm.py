import numpy as np, math
from scipy.spatial import cKDTree
def flip(g,fx,fy):
    if not fx and not fy: return g
    w,h=g['w'],g['h']
    X=(lambda x:w-x) if fx else (lambda x:x); Y=(lambda y:h-y) if fy else (lambda y:y)
    C=[(X(x),Y(y),d) for x,y,d in g['C']]
    L=[]
    for x1,y1,x2,y2 in g['L']:
        a=(X(x1),Y(y1)); b=(X(x2),Y(y2))
        if a>b: a,b=b,a
        L.append(a+b)
    A=[]
    for x,y,r,a0,a1 in g['A']:
        if fx: a0,a1=(math.pi-a1)%(2*math.pi),(math.pi-a0)%(2*math.pi)
        if fy: a0,a1=(-a1)%(2*math.pi),(-a0)%(2*math.pi)
        A.append((X(x),Y(y),r,a0,a1))
    return dict(C=C,L=L,A=A,w=w,h=h)
def frac(P,Q,tol):
    # fraction of P matched in Q and Q matched in P
    if not len(P) and not len(Q): return 1.0,1.0
    if not len(P) or not len(Q): return 0.0,0.0
    P=np.asarray(P,float); Q=np.asarray(Q,float)
    d1,_=cKDTree(Q).query(P,p=np.inf); d2,_=cKDTree(P).query(Q,p=np.inf)
    return float((d1<=tol).mean()),float((d2<=tol).mean())
def cmp1(p,t,tol=1.0):
    c=frac(p['C'],t['C'],tol); l=frac(p['L'],t['L'],tol)
    hole_ok=min(c)==1.0 and len(p['C'])==len(t['C'])
    line_ok=min(l)>=0.999
    return hole_ok,line_ok,min(c),min(l)
def compare(pred,true,tol=1.0):
    """best over 4 orientations of pred. returns (hole_ok, line_ok, hole_frac, line_frac)"""
    best=None
    for fx in (0,1):
        for fy in (0,1):
            r=cmp1(flip(pred,fx,fy),true,tol); key=(r[0] and r[1],r[0],r[2]+r[3])
            if best is None or key>best[0]: best=(key,r)
    return best[1]
