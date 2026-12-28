# EA of the DM BOX door (KI-28-xxF) against the number of DM BOX marks in the drawing's views.
# Only a single mark is used: several marks are often the same box in different views.
import re,pickle,pnqty
def check(doc,n,outdir='/tmp/full/out'):
    T=pickle.load(open('%s/%s.pkl'%(outdir,n),'rb'))[1]; marks=sum(bool(re.search(r'DM\s*BOX',t[2].upper())) for t in T)
    if marks!=1: return []
    skip=pnqty.copies(doc['parts']); f=[(i,p) for i,p in enumerate(doc['parts']) if i not in skip and p.get('q') and re.fullmatch(r'KI28\d+F',pnqty.norm(p.get('pn')) or '')]
    q=sum(p['q'] for _,p in f); return [(i,p['pn'],q) for i,p in f[:1]] if q>1 else []
