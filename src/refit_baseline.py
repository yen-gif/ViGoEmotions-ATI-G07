"""Fresh CPU refit of the published midterm linear baseline; optionally scores the original midterm rule on test."""
import sys,time,platform,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score,hamming_loss,label_ranking_average_precision_score
from threadpoolctl import threadpool_limits
from restore_inputs import read, sha
def run(root, out, control_dir=None):
    out.mkdir(parents=True,exist_ok=True)
    mid = root/'outputs'/'results'/read(root/'outputs'/'latest_run.json')['run_id']
    config = read(mid/'experiment_config.json')
    cc = config['tfidf']
    frames,targets={},{}
    for key in ('train','val'):
        f=root/'private'/'prepared'/f'{key}.csv'
        assert sha(f)==read(mid/'data_protocol.json')['prepared_sha256'][key]
        frames[key]=pd.read_csv(f,dtype=str,keep_default_na=False)
        y=np.zeros((len(frames[key]),28),np.uint8)
        for i,x in enumerate(frames[key].labels):y[i,json.loads(x)]=1
        targets[key]=y
    started=time.perf_counter()
    vectorizer=TfidfVectorizer(lowercase=True,ngram_range=tuple(cc['ngram_range']),min_df=cc['min_df'],
        max_features=cc['max_features'],sublinear_tf=cc['sublinear_tf'],token_pattern=r'(?u)\b\w+\b|[^\w\s]')
    train=vectorizer.fit_transform(frames['train'].text)
    val=vectorizer.transform(frames['val'].text)
    features_seconds=time.perf_counter()-started
    best=-1
    results=[]
    with threadpool_limits(limits=2):
        for C in cc['C_candidates']:
            model=OneVsRestClassifier(LogisticRegression(C=C,solver='liblinear',class_weight=cc['class_weight'],max_iter=cc['max_iter'],random_state=config['seed']))
            tic=time.perf_counter()
            model.fit(train,targets['train'])
            seconds=time.perf_counter()-tic
            p=model.predict_proba(val)
            y=targets['val']
            score=f1_score(y,p>=.5,average='macro')
            results.append(dict(C=C,macro_f1=score,micro_f1=f1_score(y,p>=.5,average='micro'),
                hamming_loss=hamming_loss(y,p>=.5),lrap=label_ranking_average_precision_score(y,p),
                fit_seconds=seconds,feature_seconds=features_seconds,python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,device='CPU'))
            if score>best+1e-12:
                best=score
                selected=p
                best_model=model
                selected_c=C
    with np.load(mid/'tfidf_lr'/'validation_probabilities.npz',allow_pickle=False) as a:
        assert a['sample_id'].tolist()==frames['val'].sample_id.tolist()
        print('Maximum score difference from midterm probabilities:',np.max(abs(selected-a['probability'])))
        np.savez_compressed(out/'refit_validation.npz',sample_id=a['sample_id'],y_true=y,probability=selected,label_names=a['label_names'],data_fingerprint=a['data_fingerprint'])
    pd.DataFrame(results).to_csv(out/'refit_validation.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
    if control_dir is not None:
        archived = read(mid / 'tfidf_lr' / 'run_metadata.json')
        assert selected_c == archived['selected_C']
        assert abs(best - archived['metrics']['macro_f1']) < 1e-12
        with np.load(mid / 'tfidf_lr' / 'validation_probabilities.npz', allow_pickle=False) as a:
            assert np.array_equal(selected >= 0.5, a['probability'] >= 0.5)
            names = a['label_names']
        score_control(root, mid, control_dir, best_model, vectorizer, selected_c, names)


def score_control(root, mid, dest, model, vectorizer, selected_c, labels):
    from score_final import freeze, save_npz, stat
    protocol = read(mid / 'data_protocol.json')
    path = dest / 'freeze.json'
    weight_bytes = b''.join(e.coef_.tobytes() + e.intercept_.tobytes() for e in model.estimators_)
    freeze(path, {
        'purpose': 'Descriptive follow-up for the strongest midterm baseline. RQ1 and RQ3 had already been evaluated.',
        'model': 'TF-IDF + one-vs-rest logistic regression', 'C': selected_c, 'threshold': 0.5,
        'selection': 'Original midterm rule, maximum validation Macro-F1 at 0.5, tie to smaller C.',
        'archived_configuration_sha256': sha(mid / 'experiment_config.json'),
        'archived_selection_sha256': sha(mid / 'tfidf_lr' / 'run_metadata.json'),
        'training_weight_sha256': hashlib.sha256(weight_bytes).hexdigest(),
        'idf_sha256': hashlib.sha256(vectorizer.idf_.tobytes()).hexdigest(),
        'vocab_sha256': hashlib.sha256(json.dumps(vectorizer.vocabulary_, sort_keys=True, default=int).encode()).hexdigest(),
        'fingerprint': protocol['data_fingerprint'], 'labels': labels.tolist()
    })
    saved = dest / 'test.npz'
    if not saved.exists():
        source = root / 'private' / 'prepared' / 'test.csv'
        assert sha(source) == protocol['prepared_sha256']['test']
        frame = pd.read_csv(source, dtype=str, keep_default_na=False)
        gold = np.zeros((len(frame), len(labels)), dtype=np.uint8)
        for i, ids in enumerate(frame.labels):
            gold[i, json.loads(ids)] = 1
        expected_ids = pd.read_csv(root / 'outputs/protocol/test_ids.csv', dtype=str).sample_id
        assert frame.sample_id.tolist() == expected_ids.tolist()
        scores = model.predict_proba(vectorizer.transform(frame.text))
        save_npz(saved, sample_id=frame.sample_id.to_numpy(dtype=str), y_true=gold, probability=scores,
                 label_names=labels, pred_fixed=(scores >= 0.5).astype(np.uint8),
                 label_cardinality=gold.sum(axis=1), freeze_sha=np.asarray(sha(path)))
    with np.load(saved, allow_pickle=False) as a:
        assert a['freeze_sha'].item() == sha(path)
        metrics = stat(a['y_true'], a['pred_fixed'])
        metrics['lrap'] = label_ranking_average_precision_score(a['y_true'], a['probability'])
        metrics['n'] = len(a['sample_id'])
    pd.DataFrame([metrics]).to_csv(dest / 'overall.csv', index=False)
    print('Fixed lexical baseline test:', metrics)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
