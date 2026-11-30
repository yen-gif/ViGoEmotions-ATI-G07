"""RQ2 and RQ5 with a train-only label graph plus a separate benchmark candidate."""
import json,sys,zipfile,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit,logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import precision_recall_fscore_support as prfs
from restore_inputs import read,sha
from score_final import tune, freeze, stratify

SEEDS=(42,43,44)
STRENGTHS=(0.25,0.5,1.,2.)
LEXICAL_WEIGHTS=(0.,0.15,0.30)
GRID=np.arange(5,96,5)/100

def read_frame(root,split,protocol):
    path=root/'private/prepared'/f'{split}.csv'
    assert sha(path)==protocol['prepared_sha256'][split]
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    y=np.zeros((len(df),28),dtype='uint8')
    for i,labels in enumerate(df.labels): y[i,json.loads(labels)]=1
    return df,y

def saved(directory,seed,split,frame,y,names):
    with (directory / f'seed_{seed}/predictions/paper_weighted_{split}.npz').open('rb') as stream, np.load(stream) as a:
        np.testing.assert_array_equal(a['sample_id'],frame.sample_id)
        np.testing.assert_array_equal(a['y_true'],y)
        np.testing.assert_array_equal(a['label_names'],names)
        return a['probability'].astype(float),json.loads(str(a['thresholds_json']))

def graph(y):
    # Pearson correlations on binary train labels. Each target gets at most five positive neighbors.
    c=np.corrcoef(y.T)
    np.fill_diagonal(c,0.)
    c=np.maximum(c,0.)
    order=np.argsort(-c,axis=0,kind='stable')
    np.put_along_axis(c,order[5:,:],0.,axis=0)
    return c/np.maximum(c.sum(0),1e-12)

def decode(p,g,center,strength):
    # Residual update in log-odds space. Centering uses only the previous validation probabilities.
    return expit(logit(np.clip(p,1e-6,1-1e-6))+strength*((p-center)@g))

def metric(y,d):
    pr,rec,f,_=prfs(y,d,average=None,zero_division=0)
    values=np.column_stack([pr,rec,f])
    return np.vstack([values,values.mean(0),np.average(values,axis=0,weights=y.sum(0))])

def target_thresholds(y,p,ref):
    # Choose the operating point offering the largest worst margin in precision, recall and F1.
    margins=np.stack([(metric(y,p>=t)[:28]-ref[:28]).min(1) for t in GRID])
    def key(i,j):return (round(margins[i,j],12),-round(abs(GRID[i]-.5),10),GRID[i])
    return [float(GRID[max(range(len(GRID)),key=lambda i:key(i,j))]) if y[:,j].any() else 1.000001 for j in range(28)]

def main(root,original,out):
    tic=time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    protocol=read(root/'outputs/protocol/protocol.json')
    tiers=read(root/'outputs/protocol/frequency_tiers.json')
    names=tiers['labels']
    refdf=pd.read_csv(Path(__file__).with_name('paper_table5.csv')).set_index('label').loc[names+['macro avg','weighted avg']]
    ref=refdf.to_numpy()/100
    design=dict(seeds=SEEDS,graph='top five positive Pearson train neighbors per target, normalize each column; add centered probability message to logits',strengths=STRENGTHS,
        strength_selection='highest mean validation per-label tuned macro F1 across seeds, smaller strength on tie',
        benchmark='average seed probabilities, lexical blend in probability space, graph strength zero or selected; thresholds maximize minimum validation margin vs published label precision, recall and F1',
        pool_selection='maximize number of 90 cells meeting +5pp on validation, then worst margin, then macro F1. Prefer simpler first in tie.',
        lexical_weights=LEXICAL_WEIGHTS,source=sha(Path(__file__)),inputs=({str(p.relative_to(original)): sha(p) for p in sorted(original.glob('seed_*/predictions/paper_weighted_*.npz'))} if original.is_dir() else sha(original)),prepared=protocol['prepared_sha256'],sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version())
    freeze(out/'design.json',json.loads(json.dumps(design)))
    train,yt=read_frame(root,'train',protocol)
    val,yv=read_frame(root,'val',protocol)
    g=graph(yt)
    pd.DataFrame(g,index=names,columns=names).to_csv(out/'train_graph.csv')
    # Train one complementary word/character model on training rows only.
    vectorizer=FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),
        ('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=120000,sublinear_tf=True))])
    model=OneVsRestClassifier(LogisticRegression(C=4,class_weight='balanced',solver='liblinear',random_state=42,max_iter=300))
    model.fit(vectorizer.fit_transform(train.text),yt)
    pvlex=model.predict_proba(vectorizer.transform(val.text))
    directory = original if original.is_dir() else zipfile.Path(original)
    vs={s:saved(directory,s,'validation',val,yv,names) for s in SEEDS}
    centers={s:vs[s][0].mean(0) for s in SEEDS}
    trials=[]; locks={}
    for strength in STRENGTHS:
        scores=[]
        for s in SEEDS:
            p=decode(vs[s][0],g,centers[s],strength)
            ts=tune(yv,p)
            locks[strength,s]=ts
            scores.append(metric(yv,p>=ts['per_label'])[-2,2])
        trials.append((np.mean(scores),strength))
    strength=max(trials,key=lambda x:(x[0],-x[1]))[1]
    ve=np.mean([v[0] for v in vs.values()],axis=0)
    options=[]
    for w in LEXICAL_WEIGHTS:
        base=(1-w)*ve+w*pvlex
        for alpha in (0.,strength):
            p=decode(base,g,base.mean(0),alpha)
            ts=target_thresholds(yv,p,ref)
            delta=metric(yv,p>=ts)-ref
            rank=(int((delta>=.05).sum()),float(delta.min()),float(delta[-2,2]))
            options.append((rank,w,alpha,ts,base.mean(0)))
    rank,w,alpha,chosen,center=max(options,key=lambda x:x[0])
    freeze(out/'freeze.json',dict(strength=float(strength),grid_validation=trials,thresholds={str(s):locks[strength,s] for s in SEEDS},
        centers={str(s):centers[s].tolist() for s in SEEDS},ensemble_targets=chosen,ensemble_center=center.tolist(),lexical_weight=w,ensemble_alpha=alpha,
        validation_candidates=[dict(count=r[0],min_margin=r[1],macro_margin=r[2],lex=weight,strength=a) for r,weight,a,*_ in options],
        graph_sha=sha(out/'train_graph.csv'),design_sha=sha(out/'design.json')))
    test,y=read_frame(root,'test',protocol)
    xs={s:saved(directory,s,'test',test,y,names) for s in SEEDS}
    rows={}; audit=[]
    def record(split,model_name,mat):
        for i,label in enumerate(refdf.index):
            for j,m in enumerate(refdf.columns):
                audit.append(dict(split=split,model=model_name,label=label,metric=m,ours_pct=100*mat[i,j],paper_pct=100*ref[i,j],
                    delta_pp=100*(mat[i,j]-ref[i,j]),target_pct=100*(ref[i,j]+.05),meets_target=bool(mat[i,j]-ref[i,j]>=.05-1e-12)))
    for split,data,ys,frame,lex in [('validation',vs,yv,val,pvlex),('test',xs,y,test,model.predict_proba(vectorizer.transform(test.text)))]:
        bmetrics=[];gmetrics=[]
        for s,(p,bt) in data.items():
            gt=locks[strength,s]; gp=decode(p,g,centers[s],strength)
            for name,prob,ts,bucket in [('independent',p,bt,bmetrics),('graph',gp,gt,gmetrics)]:
                bucket.append(metric(ys,prob>=ts['per_label']))
                rows[split,f'{name}_{s}']=(frame.sample_id.to_numpy(dtype=str),ys,prob,ts)
        record(split,'independent_mean',np.mean(bmetrics,axis=0))
        record(split,'graph_mean',np.mean(gmetrics,axis=0))
        mix=(1-w)*np.mean([v[0] for v in data.values()],axis=0)+w*lex
        ep=decode(mix,g,center,alpha)
        record(split,'target_ensemble',metric(ys,ep>=chosen))
        # Target thresholds use a different objective from the graph-only RQ5 comparison.
        rows[split,'target_ensemble']=(frame.sample_id.to_numpy(dtype=str),ys,ep,{'fixed':.5,'per_label':chosen})
    pairs=pd.read_csv(root/'outputs/eda/train_label_pairs.csv').iloc[:3][['label_a','label_b']].values.tolist()
    tables=stratify(rows,out,names,tiers['tiers'],pairs)
    audit=pd.DataFrame(audit)
    audit.to_csv(out/'paper_comparison.csv',index=False)
    for key,group in [('frequency_tiers','tier'),('cardinality','cardinality'),('overall',None)]:
        df=tables[key].query("condition!='target_ensemble'").copy()
        df[['model','seed']]=df.condition.str.split('_',expand=True)
        idx=['split','strategy','seed']+([group] if group else [])
        wide=df.pivot(index=idx,columns='model',values='macro_f1')
        wide['delta_graph_minus_independent']=wide.graph-wide.independent
        wide.reset_index().to_csv(out/f'{key}_paired.csv',index=False)
    print(audit.query("split=='test' and label=='macro avg' and metric=='f1'").to_string(index=False),flush=True)
    (out/'elapsed_seconds.txt').write_text(str(time.monotonic()-tic))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
