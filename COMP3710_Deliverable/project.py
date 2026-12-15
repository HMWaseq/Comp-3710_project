"""Offline COMP 3710 feature-selection experiment."""
import argparse, json, math, time, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent
SEEDS=[11,22,33,44,55]
BUDGET,PENALTY,T0,COOL=100,.025,.015,.95
RF=dict(n_estimators=10,max_depth=7,min_samples_leaf=2,max_features='sqrt',n_jobs=1)

def prepare(path):
    raw=pd.read_csv(path,dtype=str)
    h=int(raw.index[raw['Unnamed: 913'].eq('Label')][0])
    a=raw.iloc[:h].copy(); b=raw.iloc[h+1:].copy()
    b.columns=raw.iloc[h].str.replace(':','_',regex=False)
    assert not b.columns.duplicated().any()
    meta=['time','State','Attack','Label','interface']
    common=[c for c in a.columns if c in b.columns and c not in meta]
    data=pd.concat([a[common+meta],b[common+meta]],ignore_index=True)
    valid=data.Label.isin(['attack','benign']) & pd.to_numeric(data.time,errors='coerce').notna()
    data=data.loc[valid].reset_index(drop=True)
    y=data.Label.eq('attack').astype(int).to_numpy()
    # Temporal proxy groups, not verified recording sessions.
    t=pd.to_numeric(data.time).to_numpy()
    m=data[['State','Attack','interface','Label']]
    change=m.ne(m.shift()).any(axis=1).to_numpy(); change[1:] |= np.diff(t)<-2
    run=np.cumsum(change)
    group=pd.factorize(pd.MultiIndex.from_arrays([run,np.floor(t/60).astype(int)]))[0]
    gt=pd.DataFrame({'g':group,'y':y}).drop_duplicates(); assert gt.g.is_unique
    tr_g,tmp_g=train_test_split(gt.g.to_numpy(),test_size=.4,random_state=3710,stratify=gt.y)
    va_g,te_g=train_test_split(tmp_g,test_size=.5,random_state=3710,stratify=gt.set_index('g').loc[tmp_g].y)
    tr,va,te=[np.flatnonzero(np.isin(group,g)) for g in [tr_g,va_g,te_g]]
    vals=data[common].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    v=vals.iloc[tr]; keep=v.columns[(v.notna().mean()>=.95)&(v.nunique()>1)]
    X=vals[keep].fillna(v[keep].median()).to_numpy(dtype=np.float32)
    assert not (set(tr_g)&set(va_g) or set(tr_g)&set(te_g) or set(va_g)&set(te_g))
    assert all(len(np.unique(y[i]))==2 for i in [tr,va,te])
    info=dict(raw_rows=len(raw),raw_columns=len(raw.columns),header_index=h,common_candidates=len(common),usable_rows=len(y),features=len(keep),benign=int((y==0).sum()),attack=int(y.sum()),groups=len(gt),splits={n:dict(rows=len(i),attack=int(y[i].sum()),benign=int((y[i]==0).sum()),groups=len(set(group[i]))) for n,i in zip(['train','validation','test'],[tr,va,te])},sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),feature_names=keep.tolist())
    return X,y,tr,va,te,info

def model(seed): return RandomForestClassifier(random_state=seed,**RF)
def neighbor(s,rng):
    n=s.copy(); choices=np.arange(len(s)) if s.sum()>1 else np.flatnonzero(~s)
    if len(choices): n[rng.choice(choices)]^=True
    return n

def search(X,y,tr,va,seed,method):
    rng=np.random.default_rng(seed); d=X.shape[1]; trace=[]
    def score(s):
        m=model(seed); m.fit(X[tr][:,s],y[tr]); f=f1_score(y[va],m.predict(X[va][:,s]),zero_division=0)
        return float(f-PENALTY*s.sum()/d),float(f)
    def initial():
        s=np.zeros(d,dtype=bool); s[rng.choice(d,max(1,d//2),replace=False)]=True; return s
    s=initial(); j,f=score(s); best=s.copy(); best_j=j
    trace.append(dict(seed=seed,method=method,fit=1,kind='initial',candidate_j=j,current_j=j,best_j=j,features=int(s.sum()),accepted=True,temperature=T0 if method=='SA' else None))
    for fit in range(2,BUDGET+1):
        restart=method=='HC' and (fit-1)%25==0
        n=initial() if restart else neighbor(s,rng)
        nj,nf=score(n); temp=T0*COOL**(fit-2); delta=nj-j
        accept=restart or delta>=0 or (method=='SA' and rng.random()<math.exp(delta/temp))
        if accept: s,j,f=n,nj,nf
        if j>best_j: best,best_j=s.copy(),j
        trace.append(dict(seed=seed,method=method,fit=fit,kind='restart' if restart else 'neighbor',candidate_j=nj,current_j=j,best_j=best_j,features=int(s.sum()),accepted=bool(accept),temperature=temp if method=='SA' else None))
    assert len(trace)==BUDGET and best.any()
    return best,trace

def select_seed(args):
    X,y,tr,va,seed=args
    sa,st=search(X,y,tr,va,seed,'SA'); hc,ht=search(X,y,tr,va,seed,'HC')
    rank=model(seed); rank.fit(X[tr],y[tr]); order=np.argsort(-rank.feature_importances_,kind='stable')
    top=np.zeros(X.shape[1],dtype=bool); top[order[:sa.sum()]]=True
    return seed,{'All':np.ones(X.shape[1],dtype=bool),'SA':sa,'HC':hc,'Top-k':top},st+ht

def evaluate(X,y,tr,va,te,seed,method,s):
    train=np.r_[tr,va]; m=model(seed); m.fit(X[train][:,s],y[train]); xx=X[te][:,s]
    pred=m.predict(xx); timings=[]
    for _ in range(5):
        start=time.perf_counter(); m.predict(xx); timings.append((time.perf_counter()-start)*1000/len(te))
    tn,fp,fn,tp=confusion_matrix(y[te],pred,labels=[0,1]).ravel()
    return dict(seed=seed,method=method,features=int(s.sum()),precision=precision_score(y[te],pred,zero_division=0),recall=recall_score(y[te],pred,zero_division=0),f1=f1_score(y[te],pred,zero_division=0),fpr=fp/(fp+tn),ms_per_row=float(np.median(timings)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=ROOT/'EVSE-B-HPC-Kernel-Events-Combined.csv'); p.add_argument('--output',type=Path,default=ROOT/'results'); p.add_argument('--workers',type=int,default=1); p.add_argument('--show-results',action='store_true'); a=p.parse_args()
    if a.show_results:
        print(pd.read_csv(a.output/'metrics.csv').to_string(index=False)); return
    X,y,tr,va,te,info=prepare(a.data); print(json.dumps({k:v for k,v in info.items() if k!='feature_names'},indent=2),flush=True)
    a.output.mkdir(parents=True,exist_ok=True); (a.output/'dataset.json').write_text(json.dumps(info,indent=2))
    args=[(X,y,tr,va,seed) for seed in SEEDS]; selected=[]
    # All selection finishes before final test evaluation.
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(select_seed,args):
            selected.append(result); print('Completed both searches for seed',result[0],flush=True)
    rows=[]; traces=[]; features={}
    for seed,masks,trace in selected:
        traces+=trace; features[str(seed)]={m:[name for name,yes in zip(info['feature_names'],s) if yes] for m,s in masks.items()}
        for m,s in masks.items(): rows.append(evaluate(X,y,tr,va,te,seed,m,s))
    r=pd.DataFrame(rows); base=r[r.method=='All'].set_index('seed'); r['reduction']=1-r.features/info['features']; r['f1_delta']=r.f1-r.seed.map(base.f1); r['recall_delta']=r.recall-r.seed.map(base.recall); r['target_met']=(r.reduction>=.2)&(r.f1_delta>=0)&(r.recall_delta>=-.02)
    r.to_csv(a.output/'metrics.csv',index=False); pd.DataFrame(traces).to_csv(a.output/'search_trace.csv',index=False); (a.output/'subsets.json').write_text(json.dumps(features,indent=2)); r.groupby('method',sort=False)[['features','precision','recall','f1','fpr','ms_per_row','reduction']].agg(['mean','std']).to_csv(a.output/'summary.csv'); print(r.to_string(index=False))
    assert len(rows)==20 and len(traces)==1000
if __name__=='__main__': main()
