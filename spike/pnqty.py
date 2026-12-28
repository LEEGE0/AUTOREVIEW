# quantity by 품번 only (any size): total EA of a 품번 per drawing that is the same in almost all other drawings
import re,collections
def norm(pn): return re.sub(r'[\s_\-/()]','',pn.upper()) if pn else None
def copies(parts):
    "indexes of labels that repeat a part of the parts list on a design sheet far to its left (or right)"
    g=collections.defaultdict(list)
    for i,p in enumerate(parts):
        if p.get('L') and p.get('bb'): g[p['t'],p['L'],p['W'],p.get('nh')].append(i)
    xs=[p['bb'][0] for p in parts if p.get('bb')]
    if not xs: return set()
    mid=sorted(xs)[len(xs)//2]; out=set()
    for v in g.values():
        near=[i for i in v if abs(parts[i]['bb'][0]-mid)<=11000]
        if near: out|={i for i in v if i not in near}
    return out
def totals(doc):
    r=collections.defaultdict(int); bad=set(); c=copies(doc['parts'])
    for i,p in enumerate(doc['parts']):
        k=norm(p.get('pn'))
        if not k or k.startswith('RAL') or i in c: continue
        if not p.get('q'): bad.add(k); continue
        r[k]+=p['q']
    return {k:v for k,v in r.items() if k not in bad}
def check(D,n,mind=10,share=.95,T=None):
    T=T or {m:totals(d) for m,d in D.items()}; me=T[n]; out=[]
    for k,v in me.items():
        o=[t[k] for m,t in T.items() if m!=n and k in t]
        if len(o)<mind: continue
        c,m=collections.Counter(o).most_common(1)[0]
        if m/len(o)>=share and c!=v: out.append((k,v,c,m,len(o)))
    return out
if __name__=='__main__':
    import pickle
    D=pickle.load(open('/tmp/one/res/docs3.pkl','rb')); new='4b492895f449'; old=pickle.load(open('/tmp/one_2cee1c48f819/res/docs3.pkl','rb'))['2cee1c48f819']
    B={k:v for k,v in D.items() if k!=new}; T={m:totals(d) for m,d in B.items()}
    for md in(8,10,15):
        F={n:check(B,n,md,T=T) for n in B}; print(md,'flags',sum(map(len,F.values())),'drawings',sum(bool(v) for v in F.values()))
        for nm,x in(('1221',old),('1223',D[new])): T2=dict(T); T2['x']=totals(x); print('  ',nm,check(None,'x',md,T=T2),T2['x'].get('KI2870F'),T2['x'].get('KI28D70'))
    print([(B[n]['meta']['name'],f) for n,f in F.items() if f][:25])
    for k in('KI2870F','KI28D70','KPI23B16A'): print(k,collections.Counter(t[k] for t in T.values() if k in t))
    fam=collections.Counter(); 
    for t in T.values():
        for k,v in t.items():
            if re.fullmatch(r'KI28\d+F',k): fam[k,v]+=1
    print(fam)
