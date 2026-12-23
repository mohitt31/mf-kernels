#!/usr/bin/env python3
"""validate_v2_pairs.py - regret-free check of model v2 accounting (track I): for every (W, p) and every pair of
FAIR candidates, |log predicted speed ratio - log measured ratio| (median) and the share ordered right, for each
accounting step (COUNT_FUSED, FIX_MID, TILE_COUNTS). Dev fair_*.csv only, no timing.  python3 mfgen/gen/validate_v2_pairs.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE, ".."))
import sys, csv, glob, math, statistics as st, itertools
sys.path.insert(0,'model'); import model_v2 as v2, model_v1 as v1
from collections import defaultdict
mach=v2.load_machine('dev_goldencove')
m=defaultdict(lambda: defaultdict(list)); mc=defaultdict(lambda: defaultdict(list))
for f in glob.glob('results/fair_*_r*.csv'):
    cc=os.path.basename(f).split('_')[1]   # fair_<compiler>_r<k>.csv
    for r in csv.DictReader(open(f)):
        m[(int(r['W']),int(r['p']))][r['kernel']].append(float(r['gflops']))
        mc[(cc,int(r['W']),int(r['p']))][r['kernel']].append(float(r['gflops']))
PER_COMPILER = '--per-compiler' in sys.argv   # track M: score each compiler's model against that compiler's own runs
def evaluate(label):
  for comp in ('g++','clang++'):
    cal=v2.load_calibration('native',comp); v2.load_tile_counts(comp)
    errs=[]; conc=disc=0
    for W in (4,8):
      for p in range(1,9):
        nq,nd=p+2,p+1; names=v2.FAIR[W]
        meas={k:st.median((mc[(comp,W,p)] if PER_COMPILER else m[(W,p)])[k]) for k in names}
        pred={}
        for nm,(a,q,k) in names.items():
          pred[nm]=1.0/v2.cost_v2(a,W,nq,nd,q,k,nq*nd,1,mach,cal.get(v2.tmpl_name(nm,nq,nd,False)))[0]
        for x,y in itertools.combinations(names,2):
          pm=math.log(pred[x]/pred[y]); mm=math.log(meas[x]/meas[y]); errs.append(abs(pm-mm))
          if pm*mm>0: conc+=1
          elif pm*mm<0: disc+=1
    print(f"{label:22} {comp:7} pairwise speed-ratio error: median {math.exp(st.median(errs))-1:.1%}, ordering right {conc}/{conc+disc}")
# (an earlier variant that removed v1's direct store block on the loop-audit path, track I, is superseded by the
#  whole-tile counts: notes/trackI.md and notes/trackN.md keep its numbers)
for lab,(cf,fm,tc) in {"track F (double count)":(False,False,False),"eo fix (dcc4d43)":(True,False,False),
                       "+ mid row":(True,True,False),"whole-tile counts (M)":(True,True,True)}.items():
  v2.COUNT_FUSED,v2.FIX_MID,v2.TILE_COUNTS=cf,fm,tc; evaluate(lab)
v2.TILE_COUNTS=False
