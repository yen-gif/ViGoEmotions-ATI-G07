"""Paired RQ4 inference with the frozen RQ1 model and thresholds."""
from pathlib import Path
import json, re, sys, unicodedata, time
import numpy as np
import pandas as pd
from bilstm_cpu import BiLSTM, load_data, infer
from restore_inputs import sha, read
from score_final import stat, save_npz
from sklearn.metrics import f1_score

def accents(s):
    decomposed = unicodedata.normalize('NFD', s.replace('đ','d').replace('Đ','D'))
    return unicodedata.normalize('NFC',''.join(c for c in decomposed if unicodedata.category(c) != 'Mn' or c not in '\u0300\u0301\u0303\u0309\u0323\u0302\u0306\u031b'))

def punctuation(s):
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c for c in s).split())

def main(root, weights, rq1, out):
    out.mkdir(parents=True, exist_ok=True)
    lock=read(rq1/'configs/freeze.json')
    assert sha(weights)==lock['checkpoint_sha256']
    run=read(root/'outputs/latest_run.json')['run_id']
    path=root/'private/models'/run/'bilstm_vocabulary.json'
    assert sha(path)==lock['vocab_sha256']
    vocab=read(path)
    model=BiLSTM(len(vocab))
    with np.load(weights) as w:
        for k in model.p: model.p[k][:]=w[k]
    rows=[]; by_label=[]
    for split,part in [('validation','val'),('test','test')]:
        frame=pd.read_csv(root/'private/prepared'/f'{part}.csv',dtype=str,keep_default_na=False)
        _,y,ids,_=load_data(root,part)
        old=np.load(rq1/'predictions'/f'bilstm_cpu_{split}.npz')
        np.testing.assert_array_equal(ids,old['sample_id'])
        np.testing.assert_array_equal(y,old['y_true'])
        for name,fn in [('clean',lambda s:s),('no_accents',accents),('no_punctuation',punctuation)]:
            tic=time.monotonic(); texts=frame.text.map(fn)
            seq=[[vocab.get(t,1) for t in re.findall(r'(?u)\b\w+\b|[^\w\s]',s.lower())[:128]] or [1] for s in texts]
            p=infer(model,seq)
            if name=='clean': np.testing.assert_allclose(p,old['probability'],atol=1e-6)
            pred={f'pred_{k}':(p>=v).astype('uint8') for k,v in lock['thresholds'].items()}
            d=pred['pred_per_label']
            rows.append(dict(split=split,condition=name,n=len(ids),changed=int((texts!=frame.text).sum()),inference_seconds=time.monotonic()-tic,**stat(y,d)))
            for label,score in zip(lock['labels'],f1_score(y,d,average=None,zero_division=0)):
                by_label.append(dict(split=split,condition=name,label=label,f1=score))
            save_npz(out/f'{split}_{name}.npz',sample_id=ids,y_true=y.astype('uint8'),probability=p,label_names=np.array(lock['labels']),label_cardinality=y.sum(1),thresholds_json=json.dumps(lock['thresholds']),**pred)
    df=pd.DataFrame(rows)
    df['delta_clean']=df.macro_f1-df.split.map(df.query("condition=='clean'").set_index('split').macro_f1)
    df.to_csv(out/'overall.csv',index=False)
    pd.DataFrame(by_label).to_csv(out/'per_label.csv',index=False)
if __name__=='__main__': main(*map(Path,sys.argv[1:]))
