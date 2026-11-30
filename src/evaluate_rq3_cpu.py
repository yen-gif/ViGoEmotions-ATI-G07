"""Test the frozen CPU extension and compare against saved, unchanged BCE predictions."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from bilstm_cpu import BiLSTM,load_data,infer
from restore_inputs import sha,read
from score_final import freeze,save_npz,tune,stratify

def run(root,weights,rq1,out,protocol_file):
    prior=read(rq1/'configs'/'freeze.json')
    names=prior['labels'];tiers=prior['train_tiers']['tiers']
    val,y,ids,nv=load_data(root,'val');model=BiLSTM(nv)
    with np.load(weights/'best.npz',allow_pickle=False) as w:
        for k in model.p:model.p[k][:]=w[k]
    with np.load(weights/'validation_raw.npz',allow_pickle=False) as a:
        p=a['probability']
        assert np.array_equal(a['y_true'],y) and np.array_equal(ids,a['sample_id'])
    np.testing.assert_allclose(p,infer(model,val),atol=1e-6,rtol=1e-6)
    ts=tune(y,p)
    r={('validation','class_balanced'):(ids,y.astype('uint8'),p,ts)}
    lock=out/'configs'/'freeze.json'
    freeze(lock,dict(protocol=read(protocol_file),rq1_freeze_sha=sha(rq1/'configs'/'freeze.json'),thresholds=ts,
        source_checkpoint_sha=sha(weights/'best.npz'),history_sha=sha(weights/'history.csv'),validation_sha=sha(weights/'validation_raw.npz')))
    test,yt,it,_=load_data(root,'test')
    path=out/'test_raw.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as a:
            assert a['freeze_sha'].item()==sha(lock) and np.array_equal(it,a['sample_id'])
            pt=a['probability']
    else:
        pt=infer(model,test)
        save_npz(path,probability=pt,sample_id=it,freeze_sha=np.asarray(sha(lock)))
    r['test','class_balanced']=(it,yt.astype('uint8'),pt,ts)
    for split in ('validation','test'):
        with np.load(rq1/'predictions'/f'bilstm_cpu_{split}.npz',allow_pickle=False) as a:
            assert np.array_equal(a['sample_id'],r[split,'class_balanced'][0]) and np.array_equal(a['y_true'],r[split,'class_balanced'][1])
            r[split,'bce']=(a['sample_id'],a['y_true'],a['probability'],prior['thresholds'])
    tables=stratify(r,out,names,tiers,prior['train_pairs'])
    tbl=tables['frequency_tiers'].query("split=='test' and tier=='tail'").pivot(index='strategy',columns='condition',values='macro_f1')
    tbl['delta_cb_minus_bce']=tbl.class_balanced-tbl.bce
    tbl.to_csv(out/'tables'/'tail_contrast.csv')
    print(tbl.to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):run(*map(Path,sys.argv[1:]))
