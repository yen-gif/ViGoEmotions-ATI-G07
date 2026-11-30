"""Run RQ1 with a single recovered-architecture checkpoint; freeze before loading test."""
import json,sys,time,platform,hashlib
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn
from bilstm_cpu import BiLSTM,load_data,infer
from restore_inputs import read,sha
from score_final import tune,stratify,audit,bootstrap,freeze,save_npz
from threadpoolctl import threadpool_limits

def run(root,ck,out,design):
    out.mkdir(parents=True,exist_ok=True)
    inputs=root/'outputs'
    protocol=read(inputs/'protocol'/'protocol.json')
    tiers=read(inputs/'protocol'/'frequency_tiers.json')
    runid=read(inputs/'latest_run.json')['run_id']
    names=tiers['labels']
    xv,yv,ids,nv=load_data(root,'val')
    weights=ck/'best.npz'; model=BiLSTM(nv)
    with np.load(weights,allow_pickle=False) as w:
        for k in model.p:model.p[k][:]=w[k]
    with np.load(ck/'validation_raw.npz',allow_pickle=False) as a:
        pv=a['probability']
        assert np.array_equal(a['sample_id'],ids) and np.array_equal(a['y_true'],yv)
    np.testing.assert_allclose(infer(model,xv),pv,atol=1e-6,rtol=1e-6)
    yv=yv.astype('uint8')
    ts=tune(yv,pv)
    pairs=pd.read_csv(inputs/'eda'/'train_label_pairs.csv').iloc[:3][['label_a','label_b']].values.tolist()
    meta=dict(checkpoint_sha256=sha(weights),vocab_sha256=sha(root/'private'/'models'/runid/'bilstm_vocabulary.json'),
              fingerprint=protocol['data_fingerprint'],labels=names,thresholds=ts,train_tiers=tiers,train_pairs=pairs,
              design=read(design),history_sha256=sha(ck/'history.csv'),checkpoint_source='independent NumPy CPU refit, seed 42')
    lock=out/'configs'/'freeze.json';freeze(lock,meta)
    xt,yt,test_ids,_=load_data(root,'test');yt=yt.astype('uint8')
    raw=out/'test_raw.npz'
    if raw.exists():
        with np.load(raw,allow_pickle=False) as a:
            assert a['freeze_sha256'].item()==sha(lock) and np.array_equal(a['sample_id'],test_ids)
            pt=a['probability']; seconds=float(a['elapsed'])
    else:
        tic=time.perf_counter();pt=infer(model,xt);seconds=time.perf_counter()-tic
        save_npz(raw,sample_id=test_ids,probability=pt,freeze_sha256=sha(lock),elapsed=seconds)
    runs={('validation','bilstm_cpu'):(ids,yv,pv,ts),('test','bilstm_cpu'):(test_ids,yt,pt,ts)}
    tables=stratify(runs,out,names,tiers['tiers'],pairs)
    audit(test_ids,yt,pt,ts,names,out);bootstrap(yt,pt,ts,out)
    env=dict(seed=42,device='CPU',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
             sklearn=sklearn.__version__,pandas=pd.__version__,platform=platform.platform(),test_inference_seconds=seconds,
             trainable_parameters=sum(v.size for v in model.p.values()),train_seconds=float(pd.read_csv(ck/'history.csv').training_seconds.sum()))
    (out/'environment.md').write_text('\n'.join(f'- {k}: {v}' for k,v in env.items())+'\n')
    print(tables['overall'].to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):run(*map(Path,sys.argv[1:]))
