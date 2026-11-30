"""Recompute the matched graph and corruption tables, GPU loss metrics and benchmark comparison."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'extensions' / 'results'

def main():
    output = ROOT / 'results' / 'tables'
    graph = pd.read_csv(RESULTS / 'graph/overall_paired.csv')
    graph = graph.query("split == 'test' and strategy == 'per_label'").sort_values('seed')
    graph.to_csv(output / 'matched_graph_seeds.csv', index=False)
    print('Paired ViSoBERT Macro-F1 by seed')
    print(graph[['seed','independent','graph','delta_graph_minus_independent']].round(6).to_string(index=False))
    noise = pd.read_csv(RESULTS / 'rq4/overall.csv').query("split == 'test'")
    noise.to_csv(output / 'paired_text_corruption.csv', index=False)
    print(noise[['condition','changed','macro_f1','micro_f1']].round(6).to_string(index=False))
    gold_ids = {s: pd.read_csv(ROOT / 'splits' / f'{f}_ids.csv',dtype=str).sample_id.to_numpy()
                for s,f in [('validation','val'),('test','test')]}
    gpu = RESULTS/'visobert_seed42'
    scores = pd.read_csv(gpu/'tables/overall.csv')
    for (split,condition), rows in scores.groupby(['split','condition']):
        with np.load(gpu/'predictions'/f'{condition}_{split}.npz', allow_pickle=False) as a:
            np.testing.assert_array_equal(a['sample_id'],gold_ids[split])
            thresholds=json.loads(a['thresholds_json'].item())
            for row in rows.itertuples():
                y=a['y_true']; pred=a['probability']>=thresholds[row.strategy]
                np.testing.assert_array_equal(a['pred_'+row.strategy],pred)
                np.testing.assert_allclose([f1_score(y,pred,average='macro',zero_division=0),
                                           f1_score(y,pred,average='micro',zero_division=0),hamming_loss(y,pred)],
                                          [row.macro_f1,row.micro_f1,row.hamming_loss],atol=1e-10)
    print(f'{len(scores)} ViSoBERT loss/decoder rows verified.')
    with np.load(RESULTS/'graph/predictions/target_ensemble_test.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['sample_id'],gold_ids['test'])
        names=a['label_names'].tolist()
        y=a['y_true']; d=a['pred_per_label']
        metrics=np.column_stack(precision_recall_fscore_support(y,d,average=None,zero_division=0)[:3])
        extended=np.vstack([metrics,metrics.mean(axis=0),np.average(metrics,axis=0,weights=y.sum(axis=0))])
    benchmark=pd.read_csv(RESULTS/'graph/paper_comparison.csv').query("split=='test' and model=='target_ensemble'").copy()
    ref=pd.read_csv(ROOT/'extensions/code/paper_table5.csv').set_index('label')
    for i,name in enumerate(names+['macro avg','weighted avg']):
        for j,metric in enumerate(['precision','recall','f1']):
            row=benchmark[(benchmark.label==name)&(benchmark.metric==metric)].iloc[0]
            np.testing.assert_allclose(row.ours_pct,100*extended[i,j],atol=1e-9)
            np.testing.assert_allclose(row.paper_pct,ref.loc[name,metric],atol=1e-9)
            assert bool(row.meets_target)==(row.ours_pct>=row.paper_pct+5)
    assert len(benchmark)==90
    benchmark.to_csv(output/'benchmark_90_test.csv',index=False)
    print(f'Benchmark target met in {benchmark.meets_target.sum()} of {len(benchmark)} entries.')
if __name__=='__main__':
    main()
