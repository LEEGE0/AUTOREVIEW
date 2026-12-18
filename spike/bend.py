import numpy as np,collections
def lines(C,ax,span,minsep=0.35):
    """C: list of (x,y,d) marks; returns sorted coords along ax where >=2 marks align and are separated across the other axis"""
    g=collections.defaultdict(list)
    for c in C: g[round(c[ax]*2)/2].append(c[1-ax])
    out=[]
    for k,v in g.items():
        if len(v)>=2 and max(v)-min(v)>=minsep*span: out.append(k)
    return sorted(out)
def face(C,w,h):
    """C circles (x,y,d) in part coords (any orientation, w along x). returns inner face rect and bend line lists"""
    M=[c for c in C if round(c[2],1) in (1.5,2.0)]
    X=lines(M,0,h); Y=lines(M,1,w)
    xl=max([x for x in X if x<w*0.4],default=0); xr=min([x for x in X if x>w*0.6],default=w)
    yb=max([y for y in Y if y<h*0.4],default=0); yt=min([y for y in Y if y>h*0.6],default=h)
    return (xl,yb,xr,yt),X,Y
