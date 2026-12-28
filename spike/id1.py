# identity without 품번: same thickness + size (0.5 mm) anywhere, named or not. 품번 is only a hint.
import pickle,collections,numpy as np
import hp,review,cl
D=pickle.load(open('res/docs3.pkl','rb')); docs=sorted(D); G=pickle.load(open('res/geo.pkl','rb')); G0=pickle.load(open('res/geo0.pkl','rb'))
DOOR={(r[0],r[1]) for r in pickle.load(open('res/dcls_all.pkl','rb')) if r[7]>=0.5}; DFAM=('KI-56A','KI-56B','KI-55E'); FLOOR=('KI-08A','KI-08B')
IT=[]; PN=[]          # (doc, part index, thickness, canonical geometry without clover centres)
for n in docs:
    for i,p in enumerate(D[n]['parts']):
        g=G[n][i] or G0[n][i]
        if not g or not p.get('L'): continue
        g=hp.canon(g); g=review.strip(g) if review.isclover(g) else g; IT.append((n,i,p['t'],g)); PN.append(p.get('pn'))
POS={(a[0],a[1]):k for k,a in enumerate(IT)}
KEY=[(tuple(sorted((round(x),round(y),d) for x,y,d in g['C'])),len(g['L'])) for _,_,_,g in IT]
GRID=collections.defaultdict(list)
for k,(n,i,t,g) in enumerate(IT): GRID[(t,round(g['w']),round(g['h']))].append(k)
def near(t,g,tol=.5):
    return [j for a in (-1,0,1) for b in (-1,0,1) for j in GRID.get((t,round(g['w'])+a,round(g['h'])+b),()) if abs(IT[j][3]['w']-g['w'])<=tol and abs(IT[j][3]['h']-g['h'])<=tol]
# size classes: every part goes to the most common size within 1 mm of the same thickness
_c=collections.Counter((t,round(g['w'],1),round(g['h'],1)) for _,_,t,g in IT); _g=collections.defaultdict(list); CL={}
for s,c in _c.most_common():
    t,w,h=s; m=next((q for a in (-1,0,1) for b in (-1,0,1) for q in _g.get((t,int(w)+a,int(h)+b),()) if abs(q[1]-w)<=1 and abs(q[2]-h)<=1),None)
    if m is None: _g[(t,int(w),int(h))].append(s); m=s
    CL[s]=m
SC=[CL[(t,round(g['w'],1),round(g['h'],1))] for _,_,t,g in IT]
# door / floor by shape: classifier for doors; a size class counts as 바닥판/천장판 when KI-08A/08B dominate its named parts,
# or for unnamed parts when it is a wide plate whose size no other named family has
_n=collections.defaultdict(collections.Counter)
for s,pn in zip(SC,PN):
    if pn: _n[s]['F' if pn.startswith(FLOOR) else 'D' if pn.startswith(DFAM) else 'O']+=1
def ptype(k):
    n,i,t,g=IT[k]; c=_n[SC[k]]; s,l=sorted((g['w'],g['h']))
    if (n,i) in DOOR: return 'door'
    if c: return {'F':'floor','D':'door','O':None}[c.most_common(1)[0][0]]
    return 'floor' if s>=290 and l/s<=4 else None
TYPE=[ptype(k) for k in range(len(IT))]
K12={s for s,pn in zip(SC,PN) if pn and pn.startswith('KI-12E')}   # strips whose bend marks were dropped on purpose (user 2026-12-21)
