"""Reproduce CPU training, or verify released predictions directly."""
import sys,os,json
from pathlib import Path
import zipfile,shutil
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,hamming_loss
from restore_inputs import restore,read
def verify(code):
    for name in ('rq1','rq3_cpu'):
        src=code/'results'/name
        df=pd.read_csv(src/'tables'/'overall.csv')
        for (cond,split),group in df.groupby(['condition','split']):
            with np.load(src/'predictions'/f'{cond}_{split}.npz',allow_pickle=False) as a:
                y=a['y_true'];p=a['probability'];ts=json.loads(a['thresholds_json'].item())
                assert len(a['sample_id'])==len(set(a['sample_id']))==len(y)
                assert p.shape==y.shape and a['label_names'].tolist()[-1]=='neutral' and p.shape[1]==28
                for row in group.itertuples():
                    d=a['pred_'+row.strategy]
                    assert np.array_equal(d,p>=ts[row.strategy])
                    assert np.array_equal(a['label_cardinality'],y.sum(1))
                    computed=[f1_score(y,d,average='macro',zero_division=0),f1_score(y,d,average='micro',zero_division=0),hamming_loss(y,d)]
                    np.testing.assert_allclose(computed,[row.macro_f1,row.micro_f1,row.hamming_loss],atol=1e-12,rtol=0)
        print(name,': all metric rows reproduced from saved continuous probabilities.')
    linear = code/'results'/'linear_control'
    from score_final import stat
    from sklearn.metrics import label_ranking_average_precision_score
    from restore_inputs import sha
    with np.load(linear/'test.npz', allow_pickle=False) as a:
        assert a['freeze_sha'].item() == sha(linear/'freeze.json')
        assert np.array_equal(a['pred_fixed'], a['probability'] >= 0.5)
        metrics = stat(a['y_true'], a['pred_fixed'])
        metrics['lrap'] = label_ranking_average_precision_score(a['y_true'], a['probability'])
        expected = pd.read_csv(linear/'overall.csv').iloc[0]
        for key, value in metrics.items():
            np.testing.assert_allclose(value, expected[key], rtol=0, atol=1e-12)
    print('Fixed midterm lexical control verified on the test split.')
    review=pd.read_csv(code/'results/rq1/tables/review_40.csv',dtype={'sample_id':str})
    with np.load(code/'results/rq1/predictions/bilstm_cpu_test.npz',allow_pickle=False) as a:
        for r in review.itertuples():
            i=a['sample_id'].tolist().index(r.sample_id);j=a['label_names'].tolist().index(r.label)
            assert (a['y_true'][i,j],a['pred_per_label'][i,j])==((1,0) if r.error_type=='FN' else (0,1))
            assert str(r.note).strip() and pd.notna(r.note)
    assert review.error_type.value_counts().to_dict()=={'FN':20,'FP':20}
    print('40 audited labels verified.')
def reproduce(code,raw,work):
    from bilstm_cpu import fit,gradient_check
    from evaluate_recovery import run as rq1
    from evaluate_rq3_cpu import run as rq3
    from verify_validation import main as check_midterm
    from refit_baseline import run as linear
    from report_figures import main as figures
    from threadpoolctl import threadpool_limits
    root=work/'project'
    with zipfile.ZipFile(code/'midterm/ViGoEmotions_KetQua_Midterm.zip') as a:a.extractall(root/'outputs')
    restore(root,raw);gradient_check();res=work/'results'
    with threadpool_limits(limits=1):
        check_midterm(root,res/'tables')
        linear(root,res/'cpu_refit',res/'linear_control')
        fit(root,work/'recovery','bce')
        rq1(root,work/'recovery',res/'rq1',code/'configs/final_protocol.json')
        fit(root,work/'class_balanced','class_balanced')
        rq3(root,work/'class_balanced',res/'rq1',res/'rq3_cpu',code/'configs/rq3_cpu.json')
        figures(root,res)
    print('Fresh run:',res)
if __name__=='__main__':
    code=Path(__file__).resolve().parents[1]
    if len(sys.argv)==1 or sys.argv[1]=='verify':verify(code)
    elif sys.argv[1]=='train' and len(sys.argv)==4:reproduce(code,Path(sys.argv[2]),Path(sys.argv[3]))
    else:raise SystemExit('python src/replay.py verify | train RAW_DATA_DIR NEW_WORK_DIR')
