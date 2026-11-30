"""Measure the calibration ceiling for each label on validation only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

def main(saved,out):
    a=np.load(saved); names=a['label_names']
    paper=pd.read_csv(Path(__file__).with_name('paper_table5.csv')).set_index('label').loc[names]
    records=[];cases=[]
    for j,label in enumerate(names):
        y=a['y_true'][:,j].astype(bool);p=a['probability'][:,j]; d=a['pred_per_label'][:,j].astype(bool)
        order=np.argsort(-p,kind='stable')
        count=np.flatnonzero(np.r_[p[order][:-1]!=p[order][1:],True])+1
        true=np.cumsum(y[order])[count-1]
        prec=true/count;rec=true/y.sum();f=2*true/(count+y.sum())
        metrics=100*np.stack([prec,rec,f],axis=1)
        gain=(metrics-paper.loc[label].to_numpy()).min(1)
        best=int(gain.argmax())
        records.append(dict(label=label,support=int(y.sum()),average_precision=average_precision_score(y,p),
            precision_recall_f1_all_possible_at_plus5=bool(gain[best]>=5),best_worst_gain_pp=gain[best],diagnostic_threshold=p[order[count[best]-1]],
            false_positive=int((d&~y).sum()),false_negative=int((~d&y).sum())))
        for typ,mask in [('FP',d&~y),('FN',~d&y)]:
            for i in np.flatnonzero(mask):
                cases.append(dict(sample_id=a['sample_id'][i],label=label,error=typ,probability=p[i]))
    pd.DataFrame(records).to_csv(out/'validation_threshold_ceiling.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'validation_errors.csv',index=False)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
