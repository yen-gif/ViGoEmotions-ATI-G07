"""Restore private CSVs and the BiLSTM vocabulary using the archived midterm protocol."""
import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
import pandas as pd

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text('utf-8'))

def restore(root, sources):
    root, sources = Path(root), Path(sources)
    protocol_dir = root/'outputs'/'protocol'
    protocol = read(protocol_dir/'protocol.json')
    run = read(root/'outputs'/'latest_run.json')['run_id']
    cfg = read(root/'outputs'/'results'/run/'experiment_config.json')['bilstm']
    private = root/'private'
    (private/'prepared').mkdir(parents=True,exist_ok=True)
    for split in ('train','val','test'):
        target = private/'prepared'/f'{split}.csv'
        expected = protocol['prepared_sha256'][split]
        if target.exists() and sha(target)==expected:
            continue
        candidates = [sources/f'{split}.csv']+sorted(sources.glob(f'*-{split}.csv'))
        src = next((p for p in candidates if p.is_file() and sha(p)==protocol['source_files'][split]['sha256']), None)
        if src is None:
            raise FileNotFoundError(f'Cần {split}.csv đúng phiên bản trong {sources}')
        raw = pd.read_csv(src,dtype=str,keep_default_na=False).set_index('id',verify_integrity=True)
        ids = pd.read_csv(protocol_dir/f'{split}_ids.csv',dtype=str).sample_id
        records = raw.loc[ids]
        labels = records.labels.map(lambda x: sorted(set(ast.literal_eval(x))))
        frame = pd.DataFrame({'sample_id':ids.tolist(),'source_split':split,
                              'text':[' '.join(unicodedata.normalize('NFC',s).split()) for s in records.text],
                              'neutral_with_other':[27 in v and len(v)>1 for v in labels],
                              'labels':[json.dumps(v) for v in labels]})
        tmp = target.with_suffix('.partial.csv')
        frame.to_csv(tmp,index=False)
        if sha(tmp)!=expected:
            raise ValueError(f'Prepared data hash mismatch: {split}')
        tmp.replace(target)
    models = private/'models'/run
    models.mkdir(parents=True,exist_ok=True)
    vocab_path = models/'bilstm_vocabulary.json'
    train = pd.read_csv(private/'prepared'/'train.csv',dtype=str,keep_default_na=False)
    count = Counter(t for s in train.text for t in re.findall(r'(?u)\b\w+\b|[^\w\s]',s.lower()))
    ranked = sorted(((w,c) for w,c in count.items() if c>=cfg['min_frequency']),key=lambda z:(-z[1],z[0]))
    vocab = {'<PAD>':0,'<UNK>':1}
    vocab.update({w:i+2 for i,(w,_) in enumerate(ranked[:cfg['max_vocab']-2])})
    if vocab_path.exists() and read(vocab_path)!=vocab:
        raise ValueError('Existing vocabulary conflicts with training split.')
    if not vocab_path.exists():
        vocab_path.write_text(json.dumps(vocab,ensure_ascii=False,indent=2),'utf-8')
    return run
