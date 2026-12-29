#!/usr/bin/env python3
"""headroom.py - how far is each kernel choice from the best tile in the full candidate space?
Usage: headroom.py --pick NAME=W4.hpp,W8.hpp [--pick ...] FILE...   (fullspace.csv, --geom x, normal build)
Loss = best measured speed / speed of the choice - 1, averaged (geo-mean) over the 16 shapes x (value, deriv)."""
import argparse,csv,re,math,statistics as st,collections
ap=argparse.ArgumentParser(); ap.add_argument("--pick",action="append",default=[]); ap.add_argument("--csv"); ap.add_argument("files",nargs="+"); a=ap.parse_args()
geo=lambda v:math.exp(sum(map(math.log,v))/len(v)); pc=lambda x:100*(x-1)
picks={}
for s in a.pick:
    n,fs=s.split("=",1); d={}
    for f in fs.split(","):
        for m in re.finditer(r"nq == (\d+) && nd == (\d+)\) return &(fx|eo)_entry<(\d), (\d+), (\d+), (.*?)>",open(f).read()):
            nq,nd,al,W,q,k,rest=m.groups(); kind=None
            d.setdefault((int(W),int(nq),int(nd)),[]).append(("direct" if al=="fx" else "eo",int(q),int(k)))
    picks[n]=d   # order in file: value table first, then derivative table
T=collections.defaultdict(lambda:collections.defaultdict(list))
for f in a.files:
    for r in csv.DictReader(open(f)):
        if r["geom"]=="x": T[r["compiler"].split()[0],int(r["W"]),int(r["nq"]),int(r["nd"]),r["kind"]]["direct" if r["alg"]=="direct" else "eo",int(r["QB"]),int(r["KB"])].append(float(r["gflops"]))
rows=[]
small={4:{("direct",2,4),("direct",4,2),("eo",1,4),("eo",2,2)},8:{("direct",4,4),("eo",2,4),("eo",4,2)}}
for comp,W in sorted({k[:2] for k in T}):
    S={k[2:]:{t:st.median(v) for t,v in T[k].items()} for k in T if k[:2]==(comp,W)}
    best={s:max(v.values()) for s,v in S.items()}
    def show(n,f):
        L=[]
        for s,v in S.items():
            x=f(s,v); L.append((best[s]/x if x else None,s))
        miss=sum(l is None for l,_ in L); L=[l for l in L if l[0]]; w=max(L); print(f"  {n:34s} mean {pc(geo([l for l,_ in L])):5.1f}%  worst {pc(w[0]):5.1f}% at {w[1]}" + (f"  ({miss} picks not in space)" if miss else "")); rows.append(dict(compiler=comp,W=W,choice=n,mean=round(pc(geo([l for l,_ in L])),2),worst=round(pc(w[0]),2)))
    print(comp,"W =",W)
    show("best of the 3-4 hand-picked tiles",lambda s,v:max(v[t] for t in small[W] if t in v))
    for n,d in picks.items():
        show(f"mf-gen picks: {n}",lambda s,v:v.get(d[W,s[0],s[1]][0 if s[2]=="value" else -1]))
    # best single tile pair per compiler: one direct + one even-odd tile, best algorithm per shape
    ds={t for v in S.values() for t in v if t[0]=="direct"}; es={t for v in S.values() for t in v if t[0]=="eo"}
    full=lambda ts:[t for t in ts if all(t in v for v in S.values())]
    ts=sorted(t for v in S.values() for t in v); cnt=collections.Counter(max(v,key=v.get) for v in S.values()); print("   winners:",", ".join(f"{t[0]} q{t[1]}k{t[2]} x{c}" for t,c in cnt.most_common(8)))
    for t0 in (2,3,4): show(f"even-odd from p >= {t0}, best tile",lambda s,v:max(x for t,x in v.items() if (t[0]=="eo")==(min(s[:2])-1>=t0)))
    show("direct only, best tile",lambda s,v:max(x for t,x in v.items() if t[0]=="direct"))
if a.csv: w=csv.DictWriter(open(a.csv,"w"),rows[0].keys()); w.writeheader(); w.writerows(rows)
