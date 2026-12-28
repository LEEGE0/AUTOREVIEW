# add one new drawing to a copy of the learned data: python3 one.py <id> "<path>" <outdir>
import sys,pickle,os,re,shutil,io,contextlib,types,collections
sys.path.insert(0,'/tmp/spike'); sys.path.insert(0,'/tmp/full')
n,f,W=sys.argv[1:4]; os.makedirs(W+'/res',exist_ok=True)
src=open('/tmp/full/an1.py').read(); ns={'re':re}; exec(src[src.index('def meta(f)'):src.index('M={n:meta')],ns)
import an1b; an1b.old={n:dict(meta=ns['meta'](f))}; _,d=an1b.work(n)
import an1c; an1c.D2={n:d}; _,parts=an1c.work(n); d['parts']=parts
import geo,geo0; geo.D3={n:d}; geo0.D3={n:d}; g=geo.work(n); g0=geo0.work(n); print(d['meta'],'parts',len(parts),'linked',sum(bool(p.get('L')) for p in parts),'named',sum(bool(p.get('pn')) for p in parts),'dir',d['direction'],'views',d['nviews'])
for name,v in (('docs3',d),('geo',g[1] if isinstance(g,tuple) else g),('geo0',g0[1])):
    x=pickle.load(open('/tmp/full/res/%s.pkl'%name,'rb')); assert n not in x; x[n]=v; pickle.dump(x,open(W+'/res/%s.pkl'%name,'wb'))
