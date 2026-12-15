"""Offline demo: reproduce predictions for five held-out rows using seed 11."""
import json
import numpy as np
from project import ROOT,prepare,model
X,y,tr,va,te,info=prepare(ROOT/'EVSE-B-HPC-Kernel-Events-Combined.csv')
subset=json.loads((ROOT/'results/subsets.json').read_text())['11']['SA']
s=np.isin(info['feature_names'],subset); m=model(11); rows=np.r_[tr,va]; m.fit(X[rows][:,s],y[rows]); demo=np.r_[te[y[te]==1][:3],te[y[te]==0][:2]]; pred=m.predict(X[demo][:,s]); prob=m.predict_proba(X[demo][:,s])[:,1]
print('Seed 11 SA, selected features:',s.sum())
for i,p,v in zip(demo,pred,prob): print(f'Cleaned row {i}: actual={"attack" if y[i] else "benign"}, predicted={"attack" if p else "benign"}, attack score={v:.4f}')
