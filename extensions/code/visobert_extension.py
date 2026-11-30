"""Paired loss study plus paper-inspired comparator on a pretrained Vietnamese encoder."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import gc,hashlib,math,json,platform,random,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch,sklearn,transformers
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModel,DataCollatorWithPadding,get_linear_schedule_with_warmup
from huggingface_hub import model_info
from sklearn.metrics import f1_score
from restore_inputs import sha,read
from score_final import freeze,save_npz,tune,stratify

def reproducible(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def save_weights(path,data):
    tmp=path.with_suffix('.partial')
    torch.save(data,tmp);tmp.replace(path)

class Head(nn.Module):
    def __init__(self,name,revision,drop):
        super().__init__()
        self.encoder=AutoModel.from_pretrained(name,revision=revision,add_pooling_layer=False)
        self.head=nn.Sequential(nn.Dropout(drop),nn.Linear(self.encoder.config.hidden_size,28))
    def forward(self,tokens):
        return self.head(self.encoder(**tokens).last_hidden_state[:,0])

class Split:
    def __init__(self,frame,tok,max_len):
        self.ids=frame.sample_id.to_numpy(dtype=str);self.enc=tok(frame.text.tolist(),padding=False,truncation=True,max_length=max_len)
        self.y=np.zeros((len(frame),28),np.float32)
        for i,ls in enumerate(frame.labels):self.y[i,json.loads(ls)]=1
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):return {k:v[i] for k,v in self.enc.items()},self.y[i]

def make_loader(s,tok,cfg,epoch=None):
    pad=DataCollatorWithPadding(tok,pad_to_multiple_of=8)
    def collate(rows):
        x,y=zip(*rows);return pad(list(x)),torch.from_numpy(np.stack(y))
    return DataLoader(s,batch_size=cfg['batch_size'],shuffle=epoch is not None,generator=torch.Generator().manual_seed(cfg['seed']+(epoch or 0)),collate_fn=collate)

@torch.inference_mode()
def infer(net,s,tok,cfg):
    net.eval();out=[]
    for tokens,_ in make_loader(s,tok,cfg):
        z=net(tokens.to('cuda'))
        out.append(z.float().sigmoid().cpu().numpy())
    return np.concatenate(out)
def loss(z,y,condition,weights):
    bce=nn.functional.binary_cross_entropy_with_logits
    if condition=='bce':return bce(z,y)
    pos,neg,ratio=weights
    if condition=='paper_weighted':return bce(z,y,pos_weight=ratio)
    if condition!='class_balanced':raise ValueError(condition)
    return (bce(z,y,reduction='none')*torch.where(y.bool(),pos,neg)).mean()
def train(condition,train,val,tok,cfg,revision,folder):
    folder.mkdir(parents=True,exist_ok=True)
    meta=folder/'completed.json';best_file=folder/'best.pt';last_file=folder/'last.pt'
    if meta.exists():
        saved=read(meta)
        if best_file.is_file() and sha(best_file)==saved['sha256'] and (folder/'validation_raw.npz').is_file():
            with np.load(folder/'validation_raw.npz',allow_pickle=False) as a:
                assert np.array_equal(a['sample_id'],val.ids) and np.array_equal(a['y_true'],val.y)
                return a['probability']
        raise ValueError(f'Incomplete or modified completed condition: {condition}')
    reproducible(cfg['seed'])
    net=Head(cfg['model'],revision,cfg['dropout']).cuda()
    count=train.y.sum(axis=0).astype('float64');N=len(train)
    assert ((count>0)&(count<N)).all()
    beta=cfg['beta']
    wp=(1-beta)/(-np.expm1(count*np.log(beta)));wn=(1-beta)/(-np.expm1((N-count)*np.log(beta)))
    norm=(count*wp+(N-count)*wn)/N
    weights=tuple(torch.tensor(w,dtype=torch.float32,device='cuda') for w in [wp/norm,wn/norm,(N-count)/count])
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    batches=math.ceil(N/cfg['batch_size']);steps=math.ceil(batches/cfg['accumulation'])
    sched=get_linear_schedule_with_warmup(opt,steps,steps*cfg['epochs'])
    scaler=torch.amp.GradScaler('cuda')
    hist=[]; best=-1.;best_epoch=0
    if last_file.exists():
        s=torch.load(last_file,map_location='cpu',weights_only=True)
        net.load_state_dict(s['net']);opt.load_state_dict(s['opt']);sched.load_state_dict(s['scheduler'])
        scaler.load_state_dict(s['scaler']);hist=s['history'];best=s['best'];best_epoch=s['best_epoch']
        del s
    for epoch in range(len(hist)+1,cfg['epochs']+1):
        reproducible(cfg['seed']+epoch);net.train();opt.zero_grad(set_to_none=True);tic=time.perf_counter();sumloss=0.
        for i,(tokens,y) in enumerate(make_loader(train,tok,cfg,epoch)):
            y=y.cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                z=net(tokens.to('cuda'));v=loss(z.float(),y,condition,weights)
            if not torch.isfinite(v):raise ValueError('Nonfinite training loss')
            group_start=(i//cfg['accumulation'])*cfg['accumulation']
            group_n=min(N-group_start*cfg['batch_size'],cfg['batch_size']*cfg['accumulation'])
            scaler.scale(v*len(y)/group_n).backward();sumloss+=float(v.detach())*len(y)
            if (i+1)%cfg['accumulation']==0 or i+1==batches:
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),cfg['clip_grad_norm'])
                old=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=old:sched.step()
                opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize();sec=time.perf_counter()-tic
        p=infer(net,val,tok,cfg);score=float(f1_score(val.y,p>=.5,average='macro',zero_division=0))
        if score>best+1e-12:
            best=score;best_epoch=epoch
            save_weights(best_file,net.state_dict())
        hist.append(dict(epoch=epoch,training_seconds=sec,training_loss=sumloss/N,val_macro_f1_fixed=score))
        print(condition,hist[-1],flush=True)
        pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
        save_weights(last_file,dict(net=net.state_dict(),opt=opt.state_dict(),scheduler=sched.state_dict(),
                    scaler=scaler.state_dict(),history=hist,best=best,best_epoch=best_epoch))
    net.load_state_dict(torch.load(best_file,map_location='cpu',weights_only=True))
    p=infer(net,val,tok,cfg)
    save_npz(folder/'validation_raw.npz',sample_id=val.ids,y_true=val.y.astype('uint8'),probability=p)
    done=dict(condition=condition,epoch=best_epoch,validation_macro_fixed=best,sha256=sha(best_file),n_parameters=sum(x.numel() for x in net.parameters()),training_seconds=sum(h['training_seconds'] for h in hist))
    freeze(meta,done)
    if last_file.exists():last_file.unlink()  # disposable optimizer state after best checkpoint and scores have been verified
    del net,opt;gc.collect();torch.cuda.empty_cache()
    return p
def main(root,base,design):
    if not torch.cuda.is_available():raise RuntimeError('Chọn Runtime > Change runtime type > T4 GPU.')
    output=root/'outputs';pdir=output/'protocol';proto=read(pdir/'protocol.json');tier=read(pdir/'frequency_tiers.json')
    cfg=read(design)['rq3'];names=tier['labels'];base.mkdir(exist_ok=True,parents=True)
    def load_split(name):
        f=root/'private'/'prepared'/f'{name}.csv'
        assert sha(f)==proto['prepared_sha256'][name]
        return pd.read_csv(f,dtype=str,keep_default_na=False)
    exp=base/'experiment.json'
    revision=read(exp)['revision'] if exp.exists() else model_info(cfg['model']).sha
    freeze(exp,dict(config=cfg,revision=revision,source_sha=sha(Path(__file__)),data=proto['data_fingerprint'],labels=names))
    tok=AutoTokenizer.from_pretrained(cfg['model'],revision=revision,use_fast=False)
    tr=Split(load_split('train'),tok,cfg['max_length']);va=Split(load_split('val'),tok,cfg['max_length'])
    runs={};points=[];weights_dir=base/'private_models'
    for cond in cfg['run_order']:
        folder=weights_dir/cond
        pv=train(cond,tr,va,tok,cfg,revision,folder);ts=tune(va.y,pv)
        runs['validation',cond]=(va.ids,va.y.astype('uint8'),pv,ts)
        for strategy,thr in ts.items():
            points.append((cond,strategy,float(f1_score(va.y,pv>=thr,average='macro',zero_division=0))))
    winner=max(points,key=lambda item:item[2])
    pairs=pd.read_csv(output/'eda'/'train_label_pairs.csv').iloc[:3][['label_a','label_b']].values.tolist()
    lock=base/'public'/'configs'/'freeze.json'
    freeze(lock,dict(labels=names,revision=revision,data=proto['data_fingerprint'],settings=cfg,pairs=pairs,tiers=tier,winner=list(winner),
                    thresholds={c:runs['validation',c][3] for c in cfg['run_order']},
                    checkpoints={c:read(weights_dir/c/'completed.json') for c in cfg['run_order']}))
    test=Split(load_split('test'),tok,cfg['max_length'])
    public=base/'public'
    for cond in cfg['run_order']:
        raw=public/f'{cond}_test_raw.npz'
        if raw.exists():
            with np.load(raw,allow_pickle=False) as a:
                assert a['freeze_sha'].item()==sha(lock) and np.array_equal(a['sample_id'],test.ids)
                pt=a['probability']
        else:
            net=Head(cfg['model'],revision,cfg['dropout']).cuda(); net.load_state_dict(torch.load(weights_dir/cond/'best.pt',map_location='cpu',weights_only=True))
            tic=time.perf_counter();pt=infer(net,test,tok,cfg)
            save_npz(raw,sample_id=test.ids,probability=pt,freeze_sha=np.asarray(sha(lock)),inference_seconds=time.perf_counter()-tic)
            del net;gc.collect();torch.cuda.empty_cache()
        runs['test',cond]=(test.ids,test.y.astype('uint8'),pt,runs['validation',cond][3])
    df=stratify(runs,public,names,tier['tiers'],pairs)
    result=df['overall'].query("split=='test'").set_index(['condition','strategy']).loc[(winner[0],winner[1])]
    tail=df['frequency_tiers'].query("split=='test' and strategy=='fixed' and tier=='tail'").set_index('condition')
    summary=dict(selected_condition=winner[0],selected_strategy=winner[1],validation_macro_f1=winner[2],test_macro_f1=float(result.macro_f1),
                 delta_vs_published_06150=float(result.macro_f1)-.615,tail_delta_cb_minus_bce_fixed=float(tail.at['class_balanced','macro_f1']-tail.at['bce','macro_f1']))
    (public/'answer.json').write_text(json.dumps(summary,indent=2))
    import shutil
    for c in cfg['run_order']:shutil.copyfile(weights_dir/c/'history.csv',public/'tables'/f'{c}_training.csv')
    env=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,seed=cfg['seed'])
    (public/'environment.md').write_text('\n'.join(f'- {k}: {v}' for k,v in env.items())+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
