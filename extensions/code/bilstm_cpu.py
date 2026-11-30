"""CPU recovery run of the selected bidirectional LSTM, with explicit BPTT.

The original checkpoint is preferred when available. This independently trained
run has its own weights, validation scores and thresholds. No test access here.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import hashlib,json,time,sys,re,platform
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from restore_inputs import read,sha

def packed(sequences,reverse):
    seq=[s[::-1] if reverse else s for s in sequences]
    lengths=np.array([len(s) for s in seq])
    active=np.searchsorted(-lengths,-np.arange(1,lengths[0]+1),side='right')
    ids=np.concatenate([np.fromiter((seq[b][t] for b in range(n)),dtype=np.int64,count=n) for t,n in enumerate(active)])
    ends=np.r_[0,np.cumsum(active)]
    return ids, [slice(int(a),int(b)) for a,b in zip(ends,ends[1:])]

def mask(x,p,rng):
    return (rng.random(x.shape,dtype=np.float32)>=p).astype('float32')/(1-p) if rng is not None else 1.

def forward_dir(params,idx,seq,reverse,training,pdrop):
    w,u,b=params
    ids,slices=packed(seq,reverse)
    x=idx[ids]
    dropout=mask(x,pdrop,training)
    x=x*dropout
    gates=x@w+b
    hsize=u.shape[0]
    h=np.zeros((len(seq),hsize),np.float32);c=np.zeros_like(h)
    prev_h=np.empty((len(x),hsize),np.float32)
    prev_c=np.empty_like(prev_h); tc=np.empty_like(prev_h)
    for s in slices:
        n=s.stop-s.start
        prev_h[s]=h[:n];prev_c[s]=c[:n]
        g=gates[s]
        g+=h[:n]@u
        i,f,v,o=np.split(g,4,axis=1)
        expit(i,out=i);expit(f,out=f);np.tanh(v,out=v);expit(o,out=o)
        c[:n]=f*c[:n]+i*v
        np.tanh(c[:n],out=tc[s])
        h[:n]=o*tc[s]
    return h,(ids,slices,x,dropout,gates,prev_h,prev_c,tc)

def backward_dir(params,dh,cache):
    w,u,_=params
    ids,slices,x,drop,g,prev_h,prev_c,tc=cache
    dc=np.zeros_like(dh)
    dg=np.empty_like(g)
    for s in slices[::-1]:
        n=s.stop-s.start
        i,f,v,o=np.split(g[s],4,axis=1)
        d=dc[:n]+dh[:n]*o*(1-tc[s]**2)
        a,b,k,j=np.split(dg[s],4,axis=1)
        a[:]=d*v*i*(1-i); b[:]=d*prev_c[s]*f*(1-f)
        k[:]=d*i*(1-v**2); j[:]=dh[:n]*tc[s]*o*(1-o)
        dh[:n]=dg[s]@u.T;dc[:n]=d*f
    return [x.T@dg,prev_h.T@dg,dg.sum(axis=0)], ids,(dg@w.T)*drop

class BiLSTM:
    def __init__(self,vocab,emb=128,hidden=128,labels=28,seed=42,drop=.3):
        r=np.random.default_rng(seed)
        def rnd(a,b,scale):
            return r.uniform(-scale,scale,(a,b)).astype('float32')
        self.p={'E':r.standard_normal((vocab,emb),dtype=np.float32)}
        self.p['E'][0]=0
        for d in ('fw','bw'):
            for k,a in [('W',emb),('U',hidden)]:self.p[d+k]=rnd(a,hidden*4,hidden**-.5)
            self.p[d+'b']=(rnd(1,4*hidden,hidden**-.5)+rnd(1,4*hidden,hidden**-.5)).ravel()
        self.p['H']=rnd(2*hidden,labels,(2*hidden)**-.5);self.p['b']=rnd(1,labels,(2*hidden)**-.5).ravel()
        self.drop=drop
    def branch(self,d):
        return [self.p[d+k] for k in ('W','U','b')]
    def batch(self,sequences,gold=None,rng=None,class_weights=None):
        order=np.argsort([-len(s) for s in sequences],kind='stable')
        seq=[sequences[j] for j in order]
        a,ca=forward_dir(self.branch('fw'),self.p['E'],seq,False,rng,self.drop)
        b,cb=forward_dir(self.branch('bw'),self.p['E'],seq,True,rng,self.drop)
        h=np.concatenate([a,b],1); hd=mask(h,self.drop,rng);h=h*hd
        z=h@self.p['H']+self.p['b']
        if gold is None:return expit(z)[np.argsort(order)]
        y=gold[order]
        weight=1. if class_weights is None else np.where(y>0,class_weights[0],class_weights[1])
        loss=np.mean(weight*(np.logaddexp(0,z)-y*z))
        dz=weight*(expit(z)-y)/z.size
        grads={'H':h.T@dz,'b':dz.sum(0),'E':np.zeros_like(self.p['E'])}
        sides=np.split((dz@self.p['H'].T)*hd,2,axis=1)
        for d,s,cache in zip(('fw','bw'),sides,(ca,cb)):
            gs,ids,dx=backward_dir(self.branch(d),s.copy(),cache)
            for k,g in zip(('W','U','b'),gs):grads[d+k]=g
            np.add.at(grads['E'],ids,dx)
        return float(loss),grads

def load_data(root,split):
    run=read(root/'outputs'/'latest_run.json')['run_id']
    proto=read(root/'outputs'/'protocol'/'protocol.json')
    f=root/'private'/'prepared'/f'{split}.csv'
    assert sha(f)==proto['prepared_sha256'][split]
    v=read(root/'private'/'models'/run/'bilstm_vocabulary.json')
    df=pd.read_csv(f,dtype=str,keep_default_na=False)
    y=np.zeros((len(df),28),'float32')
    for i,ls in enumerate(df.labels):y[i,json.loads(ls)]=1
    x=[[v.get(t,1) for t in re.findall(r'(?u)\b\w+\b|[^\w\s]',s.lower())[:128]] or [1] for s in df.text]
    return x,y,df.sample_id.to_numpy(dtype=str),len(v)

def infer(model,x):
    return np.concatenate([model.batch(x[i:i+64]) for i in range(0,len(x),64)])

def save_npz(path,**items):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:np.savez(f,**items)
    tmp.replace(path)

def fit(root,out,condition="bce"):
    out.mkdir(exist_ok=True,parents=True)
    train,yt,_,nv=load_data(root,'train'); val,yv,vid,_=load_data(root,'val')
    model=BiLSTM(nv)
    class_weights=None
    if condition=='class_balanced':
        pos=yt.sum(0).astype('float64');neg=len(yt)-pos;beta=.9999
        wp=(1-beta)/(-np.expm1(pos*np.log(beta)));wn=(1-beta)/(-np.expm1(neg*np.log(beta)))
        norm=(pos*wp+neg*wn)/len(yt)
        class_weights=((wp/norm).astype('float32'),(wn/norm).astype('float32'))
        pd.DataFrame({'train_positive':pos,'positive_weight':class_weights[0],'negative_weight':class_weights[1]}).to_csv(out/'weights.csv',index=False)
    elif condition!='bce':
        raise ValueError('Unknown condition')
    p=model.p; m={k:np.zeros_like(w) for k,w in p.items()}; v={k:np.zeros_like(w) for k,w in p.items()}
    best=-1;step=0;stale=0;history=[];trained=0
    # Each epoch is independently seeded so a saved epoch can be resumed.
    if (out/'last.npz').exists():
        with np.load(out/'last.npz',allow_pickle=False) as state:
            for k in p:p[k][:]=state[k];m[k][:]=state['m_'+k];v[k][:]=state['v_'+k]
            info=json.loads(state['info'].item())
        best,step,stale,history,trained=info
    if not history:print('Begin CPU recovery with 12 epochs maximum.',flush=True)
    for epoch in range(len(history)+1,13):
        if stale>=3:break
        tic=time.perf_counter();rng=np.random.default_rng(41+epoch);perm=rng.permutation(len(train)); losses=[]
        for start in range(0,len(perm),64):
            ix=perm[start:start+64];loss,grad=model.batch([train[i] for i in ix],yt[ix],rng,class_weights)
            norm=sum(np.vdot(z,z).item() for z in grad.values())**.5
            if not np.isfinite(norm+loss):raise FloatingPointError('Nonfinite gradient/loss')
            scale=min(1.,1./(norm+1e-6));step+=1
            for k,w in p.items():
                g=grad[k]*scale;m[k]*=.9;m[k]+=.1*g;v[k]*=.999;v[k]+=.001*g*g
                w*=1-.001*.01;w-=np.float32(.001/(1-.9**step))*m[k]/(np.sqrt(v[k]/(1-.999**step))+1e-8)
            losses.append(loss*len(ix))
        sec=time.perf_counter()-tic;trained+=sec
        prob=infer(model,val);score=f1_score(yv,prob>=.5,average='macro',zero_division=0)
        if score>best+1e-12:
            best=float(score);stale=0
            save_npz(out/'best.npz',**p)
            save_npz(out/'validation_raw.npz',probability=prob,sample_id=vid,y_true=yv.astype(np.uint8))
        else:stale+=1
        history.append(dict(epoch=epoch,loss=sum(losses)/len(train),macro_f1=score,training_seconds=sec))
        info=json.dumps([best,step,stale,history,trained])
        save_npz(out/'last.npz',**p,**{'m_'+k:g for k,g in m.items()},**{'v_'+k:g for k,g in v.items()},info=np.asarray(info))
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        print(history[-1],flush=True)

def gradient_check():
    model=BiLSTM(9,4,3,2,7,0);x=[[1,2,3],[2],[3,3],[6,4,1]]
    y=np.array([[1,0],[0,1],[1,1],[0,0]],np.float32)
    loss,g=model.batch(x,y)
    for k, ix in [('E',(2,1)),('fwW',(2,8)),('bwU',(1,9)),('fwb',(5,)),('H',(2,1)),('b',(0,))]:
        original=float(model.p[k][ix]);eps=.005
        model.p[k][ix]=original+eps;plus=model.batch(x,y)[0]
        model.p[k][ix]=original-eps;minus=model.batch(x,y)[0];model.p[k][ix]=original
        np.testing.assert_allclose((plus-minus)/(2*eps),g[k][ix],atol=2e-5,rtol=.03)
    for i,s in enumerate(x):np.testing.assert_allclose(model.batch([s])[0],model.batch(x)[i],atol=1e-6)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        gradient_check()
        if len(sys.argv)>1:fit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'bce')
