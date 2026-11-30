"""Independently reconstruct archived metrics from predictions (without training)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,hamming_loss,precision_recall_fscore_support
def main(base):
    verified=0
    for study in ['joint','graph','prior/rq1','prior/rq3_cpu','rq4']:
        root=base/study
        scores=pd.read_csv(root/('overall.csv' if study=='rq4' else 'tables/overall.csv'))
        for row in scores.itertuples():
            path=root/(f'{row.split}_{row.condition}.npz' if study=='rq4' else f'predictions/{row.condition}_{row.split}.npz')
            with np.load(path) as a:
                y=a['y_true'];p=a['probability'];strategy=getattr(row,'strategy','per_label')
                np.testing.assert_equal(len(np.unique(a['sample_id'])),len(y))
                assert y.shape==p.shape and p.shape[1]==28
                assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
                d=a['pred_'+strategy]
                np.testing.assert_array_equal(d,p>=json.loads(a['thresholds_json'].item())[strategy])
                val=[f1_score(y,d,average='macro',zero_division=0),f1_score(y,d,average='micro',zero_division=0),hamming_loss(y,d)]
                np.testing.assert_allclose(val,[row.macro_f1,row.micro_f1,row.hamming_loss],atol=1e-10)
            verified+=1
    print(f'Verified {verified} metric rows from per-sample predictions.')
if __name__=='__main__':main(Path(__file__).resolve().parents[1]/'results')
