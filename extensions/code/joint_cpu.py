"""Matched classifier-chain comparison and a trainable label graph with label attention.

All branches share the same train-fitted text representation. The neural control
uses the identical parameters, initialization, optimizer and batches except for
the message from other labels. True labels never enter inference.
"""
from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
from scipy.special import expit,softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from graph_study import read_frame,graph,SEEDS
from restore_inputs import read,sha
from score_final import tune,stratify,freeze

def chain(x,y,order,use_chain):
    models=[]
    for pos,j in enumerate(order):
        features=np.column_stack((x,y[:,order[:pos]])) if use_chain else x
        clf=LogisticRegression(C=4,class_weight='balanced',solver='liblinear',random_state=42).fit(features,y[:,j])
        models.append(clf)
    def predict(samples):
        out=np.zeros((len(samples),len(order)))
        for pos,(j,clf) in enumerate(zip(order,models)):
            prev=(out[:,order[:pos]]>=.5).astype(float)
            features=np.column_stack((samples,prev)) if use_chain else samples
            out[:,j]=clf.predict_proba(features)[:,1]
        return out
    return predict

def forward(x,pars,bias):
    raw=x@pars['W']+pars['b']
    if bias is None:return expit(raw),None
    # Each receiving label j attends to the active source labels i.
    act=expit(raw)
    att=softmax(bias[None,:,:]+pars['A'][None,:,:]+2*act[:,:,None],axis=1)
    msg=(att*act[:,:,None]).sum(1)
    p=expit(raw+pars['gate']*msg)
    return p,(act,att,msg)

def fit(x,y,xv,yv,bias,seed):
    rng=np.random.default_rng(seed); n,d=x.shape; L=y.shape[1]
    pars={'W':rng.normal(0,.02,(d,L)), 'b':np.zeros(L),'A':np.zeros((L,L)),'gate':np.full(L,.2)}
    m={k:np.zeros_like(v) for k,v in pars.items()};v={k:np.zeros_like(a) for k,a in pars.items()}
    wp=(n-y.sum(0))/y.sum(0); best=-1;step=0;history=[]
    for epoch in range(1,17):
        ix=rng.permutation(n)
        for start in range(0,n,128):
            idx=ix[start:start+128];xb=x[idx];yb=y[idx]
            p,cache=forward(xb,pars,bias)
            dz=(p-yb)*(1+(wp-1)*yb)/yb.size
            dz0=dz
            gradients={}
            if cache is not None:
                act,att,msg=cache
                dm=dz*pars['gate']
                da=att*dm[:,None,:]*(act[:,:,None]-msg[:,None,:])
                gradients['A']=da.sum(0)
                gradients['gate']=(dz*msg).sum(0)
                dact=(att*dm[:,None,:]+2*da).sum(2)
                dz0=dz+dact*act*(1-act)
            gradients.update(W=xb.T@dz0,b=dz0.sum(0))
            step+=1
            for k,g in gradients.items():
                m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
                pars[k]-=.004*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        pp=forward(xv,pars,bias)[0]
        score=f1_score(yv,pp>=.5,average='macro',zero_division=0)
        history.append(dict(epoch=epoch,val_fixed_macro_f1=score))
        if score>best+1e-12:
            best=score; checkpoint={k:a.copy() for k,a in pars.items()};best_epoch=epoch
    return checkpoint,best_epoch,history

def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    proto=read(root/'outputs/protocol/protocol.json');tiers=read(root/'outputs/protocol/frequency_tiers.json')
    freeze(out/'design.json',dict(source=sha(Path(__file__)),data=proto['prepared_sha256'],seeds=list(SEEDS),train_only='word/bigram TF-IDF, SVD (192), normalized features x 8, train graph',
        neural='weighted BCE, Adam lr 0.004, 16 epochs, batch 128; checkpoint validation Macro-F1 fixed .5, earlier on tie',
        chain='train gold preceding labels; infer preceding binary predictions at .5; order descending train support then ID, one paired comparison',
        rq5='paired trainable graph+attention vs independent linear head, same text features; three seeds x fixed/global/per-label'))
    tr,y=read_frame(root,'train',proto);va,yv=read_frame(root,'val',proto)
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    svd=TruncatedSVD(n_components=192,n_iter=5,random_state=42)
    x=8*normalize(svd.fit_transform(vec.fit_transform(tr.text)))
    xv=8*normalize(svd.transform(vec.transform(va.text)))
    order=np.argsort(-y.astype(float).sum(0),kind='stable')
    g=graph(y);np.fill_diagonal(g,0.)
    # Hard mask missing edges. If a target has no positive neighbor, include all other labels uniformly.
    for j in np.flatnonzero(g.sum(0)==0):
        g[:,j]=1.;g[j,j]=0.
    bias=np.where(g>0,np.log(np.maximum(g,1e-12)),-1e4)
    solvers={};locks={};history=[];rows={}
    for mode in (False,True):
        name='chain' if mode else 'chain_control'
        solvers[name]=chain(x,y,order,mode)
    for s in SEEDS:
        for tag,prior in [('independent',None),('attention_graph',bias)]:
            name=f'{tag}_{s}';weights,ep,hist=fit(x,y,xv,yv,prior,s)
            np.savez_compressed(out/f'{name}_coefficients.npz',**weights)
            solvers[name]=lambda data,w=weights,b=prior:forward(data,w,b)[0]
            history.extend([dict(model=name,selected_epoch=ep,**r) for r in hist])
        print('Finished validation training:',s,flush=True)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    for name,fn in solvers.items():
        p=fn(xv);locks[name]=tune(yv,p)
        rows['validation',name]=(va.sample_id.to_numpy(dtype=str),yv,p,locks[name])
    freeze(out/'freeze.json',dict(thresholds=locks,chain_order=order.tolist(),history_sha=sha(out/'history.csv'),design_sha=sha(out/'design.json')))
    te,yt=read_frame(root,'test',proto);xt=8*normalize(svd.transform(vec.transform(te.text)))
    for name,fn in solvers.items():rows['test',name]=(te.sample_id.to_numpy(dtype=str),yt,fn(xt),locks[name])
    pairs=pd.read_csv(root/'outputs/eda/train_label_pairs.csv').iloc[:3][['label_a','label_b']].values.tolist()
    stratify(rows,out,tiers['labels'],tiers['tiers'],pairs)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
