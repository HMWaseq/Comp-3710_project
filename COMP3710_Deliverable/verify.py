"""Check persisted experimental invariants, independently of the search loops."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from project import ROOT,SEEDS,neighbor,prepare
p=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
r=pd.read_csv(p/'metrics.csv'); t=pd.read_csv(p/'search_trace.csv'); a=json.loads((p/'dataset.json').read_text()); s=json.loads((p/'subsets.json').read_text())
assert len(r)==20 and len(t)==1000
assert set(r.seed)==set(SEEDS) and set(r.method)=={'All','SA','HC','Top-k'}
assert (t.groupby(['seed','method']).size()==100).all()
for seed in SEEDS:
    q=r[r.seed==seed].set_index('method'); base=q.loc['All']; assert q.loc['Top-k','features']==q.loc['SA','features']
    for method,row in q.iterrows():
        assert len(s[str(seed)][method])==row.features
        assert set(s[str(seed)][method])<=set(a['feature_names'])
        assert row.tn+row.fp+row.fn+row.tp==a['splits']['test']['rows']
        assert np.isclose(row.f1,2*row.tp/(2*row.tp+row.fp+row.fn))
        assert np.isclose(row.recall,row.tp/(row.tp+row.fn))
        assert np.isclose(row.precision,row.tp/(row.tp+row.fp))
        assert np.isclose(row.fpr,row.fp/(row.fp+row.tn))
        assert bool(row.target_met)==(row.reduction>=.2 and row.f1_delta>=0 and row.recall_delta>=-.02)
    for method in ['SA','HC']:
        z=t[(t.seed==seed)&(t.method==method)]; assert z.fit.tolist()==list(range(1,101))
        assert (z.best_j.diff().dropna()>=-1e-12).all()
        assert (z.kind=='restart').sum()==(3 if method=='HC' else 0)
        assert z.features.min()>=1
rng=np.random.default_rng(11)
for mask in [np.array([True,False,False]),np.array([True,True,True])]:
    for _ in range(20):
        n=neighbor(mask,rng); assert n.any() and (n!=mask).sum()==1
X,y,tr,va,te,info=prepare(ROOT/'EVSE-B-HPC-Kernel-Events-Combined.csv'); assert info==a
assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
print('PASS: data audit, split, 1,000 search fits, five paired seeds, masks, metrics, targets, restart schedule, neighbor invariant.')
