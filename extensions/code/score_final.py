"""Shared evaluation of frozen decisions. No fitting on test."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score,hamming_loss,precision_recall_fscore_support
from restore_inputs import read

def tune(y,p):
    grid=np.arange(5,96,5)/100
    vals=np.array([f1_score(y,p>=float(t),average=None,zero_division=0) for t in grid])
    def best(col):
        return float(min(grid[np.abs(col-col.max())<=1e-12],key=lambda t:(round(abs(t-.5),10),-t)))
    return {'fixed':.5,'global':best(vals.mean(axis=1)),
            'per_label':[best(vals[:,i]) if y[:,i].any() else 1.000001 for i in range(y.shape[1])]}
def predict(p,t):
    return (p>=t).astype(np.uint8)
def stat(y,d):
    return dict(macro_f1=f1_score(y,d,average='macro',zero_division=0),
                micro_f1=f1_score(y,d,average='micro',zero_division=0),hamming_loss=hamming_loss(y,d))
def freeze(path,obj):
    if path.exists():
        if read(path)!=obj:raise ValueError(f'Frozen settings conflict at {path}')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def save_npz(path,**arrays):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)
def stratify(runs, out, names, tiers, pairs):
    for d in ['tables','figures','predictions']: (out/d).mkdir(parents=True,exist_ok=True)
    records={k:[] for k in ['overall','per_label','frequency_tiers','cardinality','pairs']}
    for (split,condition),(ids,y,p,ts) in runs.items():
        assert p.shape==y.shape and np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
        assert len(set(ids))==len(y) and set(np.unique(y)).issubset({0,1})
        card=y.sum(1)
        arrays=dict(sample_id=ids,y_true=y.astype(np.uint8),probability=p,label_names=np.array(names),label_cardinality=card,
                    condition=np.asarray(condition),split=np.asarray(split),thresholds_json=np.asarray(json.dumps(ts)))
        for strategy,t in ts.items():
            d=predict(p,t); arrays['pred_'+strategy]=d
            ref=dict(split=split,condition=condition,strategy=strategy)
            records['overall'].append({**ref,**stat(y,d),'n':len(y),'FP':int(((d==1)&(y==0)).sum()),'FN':int(((d==0)&(y==1)).sum())})
            pr,rec,f1,sup=precision_recall_fscore_support(y,d,average=None,zero_division=0)
            for j,n in enumerate(names):
                records['per_label'].append({**ref,'label':n,'tier':tiers[j],'support':sup[j],'threshold':np.broadcast_to(t,(len(names),))[j],
                                             'precision':pr[j],'recall':rec[j],'f1':f1[j]})
            for tier in ('head','mid','tail'):
                mask=np.asarray(tiers)==tier
                records['frequency_tiers'].append({**ref,'tier':tier,'n_labels':mask.sum(),**stat(y[:,mask],d[:,mask])})
            for k in range(5):
                mask=card>=4 if k==4 else card==k
                records['cardinality'].append({**ref,'cardinality':'4+' if k==4 else str(k),'n':mask.sum(),**(stat(y[mask],d[mask]) if mask.any() else {})})
            for a,b in pairs:
                i,j=names.index(a),names.index(b)
                actual=y[:,i].astype(bool)&y[:,j].astype(bool)
                both=d[:,i].astype(bool)&d[:,j].astype(bool)
                n=(actual&both).sum()
                records['pairs'].append({**ref,'a':a,'b':b,'actual':actual.sum(),'predicted':both.sum(),'correct':n,
                                         'pair_recall':n/actual.sum() if actual.any() else np.nan,'pair_precision':n/both.sum() if both.any() else np.nan})
        save_npz(out/'predictions'/f'{condition}_{split}.npz',**arrays)
    tables={k:pd.DataFrame(v) for k,v in records.items()}
    tier=tables['frequency_tiers']; keys=['split','condition','tier']
    tier=tier.merge(tier[tier.strategy=='fixed'][keys+['macro_f1']].rename(columns={'macro_f1':'fixed'}),on=keys,validate='many_to_one')
    tier['delta_vs_fixed']=tier.macro_f1-tier.fixed;tables['frequency_tiers']=tier
    for key,df in tables.items():df.to_csv(out/'tables'/f'{key}.csv',index=False)
    og=tables['overall']
    pivot=og.pivot(index=['condition','strategy'],columns='split',values=['macro_f1','micro_f1'])
    gap=pivot.xs('validation',axis=1,level=1)-pivot.xs('test',axis=1,level=1)
    gap.add_prefix('validation_minus_test_').to_csv(out/'tables'/'gap.csv')
    for cond,group in tables['per_label'].query("split=='validation' and strategy=='per_label'").groupby('condition'):
        fig,ax=plt.subplots(figsize=(7,7));ax.barh(group.label,group.threshold,color='0.35');ax.axvline(.5,color='black',linestyle='--');ax.set_xlabel('Validation-selected threshold');fig.tight_layout()
        fig.savefig(out/'figures'/f'{cond}_thresholds.png',dpi=170);plt.close(fig)
    return tables
def audit(ids,y,p,ts,names,out):
    d=predict(p,ts['per_label']).astype(bool);y=y.astype(bool);fn=y&~d;fp=~y&d;rng=np.random.default_rng(42)
    def labels(v):return ', '.join(np.array(names)[v])
    rows=[]
    for kind,mask in [('FN',fn),('FP',fp)]:
        indices=np.argwhere(mask)
        for k in rng.choice(len(indices),min(20,len(indices)),replace=False):
            i,j=indices[k]
            rows.append(dict(sample_id=ids[i],error_type=kind,label=names[j],actual_labels=labels(y[i]),predicted_labels=labels(d[i]),
                probability=float(p[i,j]),threshold=ts['per_label'][j],pred_fixed=int(p[i,j]>=ts['fixed']),pred_global=int(p[i,j]>=ts['global']),note=''))
    dest=out/'tables'/'review_40.csv'
    if not dest.exists():pd.DataFrame(rows).to_csv(dest,index=False)
    pairs=(fn.astype(int).T@fp.astype(int))
    pd.DataFrame(sorted([(names[i],names[j],int(pairs[i,j])) for i,j in np.argwhere(pairs>0)],key=lambda x:-x[-1]),
                 columns=['missed_label','added_label','count']).to_csv(out/'tables'/'confused_pairs.csv',index=False)
    pd.DataFrame([dict(sample_id=ids[i],actual_labels=labels(y[i]),predicted_labels=labels(d[i]),missed=labels(fn[i]),added=labels(fp[i])) for i in np.flatnonzero((y.sum(1)>=4)&(fn|fp).any(1))]).to_csv(out/'tables'/'complex_errors.csv',index=False)
def bootstrap(y,p,ts,out):
    a=predict(p,ts['fixed']);b=predict(p,ts['per_label'])
    def comps(d):return (2*(y*d)).astype('float32'),(y+d).astype('float32')
    mats=np.concatenate([*comps(a),*comps(b)],axis=1)
    rng=np.random.default_rng(42);samples=[]
    for _ in range(40):
        weights=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=50).astype('float32')
        n1,d1,n2,d2=np.split(weights@mats,4,axis=1)
        def rat(n,d):return np.divide(n,d,out=np.zeros_like(n),where=d>0).mean(1)
        samples.extend(rat(n2,d2)-rat(n1,d1))
    lo,hi=np.quantile(samples,[.025,.975])
    pd.DataFrame([dict(contrast='per_label-minus-fixed macro_f1',delta=stat(y,b)['macro_f1']-stat(y,a)['macro_f1'],low=lo,high=hi,draws=2000)]).to_csv(out/'tables'/'paired_bootstrap.csv',index=False)
