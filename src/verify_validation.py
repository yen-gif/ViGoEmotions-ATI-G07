"""Recompute checkpoint selection, all validation thresholds and stratified results from saved scores."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss, label_ranking_average_precision_score
from restore_inputs import read

def main(root, dest, *, archived_truth=False):
    dest.mkdir(exist_ok=True,parents=True)
    output = root/'outputs'
    run = read(output/'latest_run.json')['run_id']
    mid = output/'results'/run
    protocol = read(output/'protocol'/'protocol.json')
    tiers = read(output/'protocol'/'frequency_tiers.json')
    labels = tiers['labels']
    plan = read(mid/'final_rq1_validation_plan.json')
    split_ids = pd.read_csv(output / 'protocol' / 'val_ids.csv', dtype=str).sample_id.tolist()
    if archived_truth:
        with np.load(mid / 'tfidf_lr' / 'validation_probabilities.npz', allow_pickle=False) as saved:
            gold = saved['y_true']
    else:
        validation = pd.read_csv(root / 'private' / 'prepared' / 'val.csv', dtype=str, keep_default_na=False)
        assert validation.sample_id.tolist() == split_ids
        gold = np.zeros((len(validation), len(labels)), np.uint8)
        for i, label_ids in enumerate(validation.labels):
            gold[i, json.loads(label_ids)] = 1
    base = []
    for name in ('tfidf_lr','bilstm','phobert'):
        with np.load(mid/name/'validation_probabilities.npz',allow_pickle=False) as a:
            assert a['sample_id'].tolist()==split_ids and np.array_equal(gold,a['y_true'])
            assert a['label_names'].tolist()==labels and a['data_fingerprint'].item()==protocol['data_fingerprint']
            y,p=gold,a['probability']
        base.append(dict(model=name,macro_f1=f1_score(y,p>=.5,average='macro',zero_division=0),
                         micro_f1=f1_score(y,p>=.5,average='micro',zero_division=0),hamming_loss=hamming_loss(y,p>=.5),
                         lrap=label_ranking_average_precision_score(y,p)))
    pd.DataFrame(base).to_csv(dest/'verified_midterm.csv',index=False)
    assert max(base[1:],key=lambda r:r['macro_f1'])['model']==plan['model']=='bilstm'
    with np.load(mid/'bilstm'/'validation_probabilities.npz',allow_pickle=False) as a: p=a['probability']
    grid = plan['grid']
    arr = np.array([f1_score(y,p>=t,average=None,zero_division=0) for t in grid])
    def best(s):
        return min([t for t,v in zip(grid,s) if abs(v-max(s))<=1e-12], key=lambda t:(round(abs(t-.5),10),-t))
    assert plan['global']==best(arr.mean(axis=1))
    assert plan['per_label']==[best(arr[:,j]) if y[:,j].any() else 1.000001 for j in range(28)]
    rows,parts,per=[],[],[]
    with np.load(mid/'rq1_validation_predictions.npz',allow_pickle=False) as saved:
        assert np.array_equal(saved['y_true'],y) and np.array_equal(saved['probability'],p)
        for k in ['fixed','global','per_label']:
            d=p>=plan[k]
            assert np.array_equal(saved['pred_'+k],d)
            rows.append(dict(strategy=k,macro_f1=f1_score(y,d,average='macro'),micro_f1=f1_score(y,d,average='micro'),
                             hamming_loss=hamming_loss(y,d),FN=int(((y==1)&~d).sum()),FP=int(((y==0)&d).sum())))
            values=f1_score(y,d,average=None,zero_division=0)
            for j,label in enumerate(labels):
                per.append(dict(strategy=k,label=label,tier=tiers['tiers'][j],train_count=tiers['train_counts'][j],f1=values[j],threshold=np.broadcast_to(plan[k],(28,))[j]))
            for t in ('head','mid','tail'):
                sel=np.array(tiers['tiers'])==t
                parts.append(dict(strategy=k,tier=t,n_labels=int(sel.sum()),macro_f1=float(values[sel].mean())))
    for name,table in [('verified_validation_rq1',rows),('validation_frequency_tiers',parts),('validation_labels',per)]:
        pd.DataFrame(table).to_csv(dest/f'{name}.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(parts).pivot(index='tier',columns='strategy',values='macro_f1').round(5).to_string())
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]),Path(sys.argv[2]))
