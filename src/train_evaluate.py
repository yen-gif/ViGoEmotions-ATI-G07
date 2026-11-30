# %% 1 Cài thư viện và mở cùng thư mục Drive với notebook 1
import os, sys, importlib.util, subprocess
from pathlib import Path
RUN_BILSTM = os.environ.get('VIGO_RUN_NEURAL','1') == '1'
RUN_PHOBERT = os.environ.get('VIGO_RUN_PHOBERT',os.environ.get('VIGO_RUN_NEURAL','1')) == '1'
ALLOW_CPU_NEURAL = os.environ.get('VIGO_ALLOW_CPU','0') == '1'
RESUME = True
if os.environ.get('VIGO_SKIP_INSTALL') != '1':
    base = {'numpy':'numpy<3','pandas':'pandas<3','sklearn':'scikit-learn==1.8.0',
            'scipy':'scipy<2','matplotlib':'matplotlib<4','joblib':'joblib<2'}
    if RUN_BILSTM or RUN_PHOBERT:
        base['torch']='torch>=2.3,<3'
    if RUN_PHOBERT:
        base.update({'transformers':'transformers==4.57.3','py_vncorenlp':'py_vncorenlp==0.1.4',
                     'huggingface_hub':'huggingface-hub>=0.34,<1','safetensors':'safetensors>=0.4'})
    missing=[pkg for mod,pkg in base.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*missing])
IN_COLAB = importlib.util.find_spec('google.colab') is not None if importlib.util.find_spec('google') else False
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
DEFAULT_ROOT='/content/drive/MyDrive/ViGoEmotions' if IN_COLAB else './ViGoEmotions'
PROJECT_DIR=Path(os.environ.get('VIGO_PROJECT_DIR',DEFAULT_ROOT)).expanduser().resolve()
PUBLIC=PROJECT_DIR/'outputs'; PRIVATE=PROJECT_DIR/'private'
if not (PUBLIC/'protocol'/'preprocess_complete.json').is_file():
    raise FileNotFoundError('Chưa có đầu ra notebook 1. Chạy notebook 1 hoặc kiểm tra PROJECT_DIR.')
print('Dự án:',PROJECT_DIR)

# %% 2 Cấu hình cố định và nạp train cùng validation
import json, hashlib, time, random, re, math, platform, warnings, shutil, gc
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from IPython.display import display
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score,hamming_loss,label_ranking_average_precision_score,precision_recall_fscore_support
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

def write_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
protocol=json.loads((PUBLIC/'protocol'/'protocol.json').read_text())
label_metadata=json.loads((PUBLIC/'protocol'/'label_mapping.json').read_text())['labels']
LABELS=[x['label'] for x in label_metadata]
assert len(LABELS)==28 and LABELS[-1]=='neutral'
DATA_FINGERPRINT=protocol['data_fingerprint']
CFG={'seed':42,'selection_metric':'validation_macro_f1_at_0.5','comparison':'>=',
     'fixed_threshold':0.5,'zero_division':0,'label_count':28,'code_version':'vigo_midterm_1.1_standard_bce',
     'tfidf':{'C_candidates':[1.0,4.0],'class_weight':'balanced','max_features':40000,
               'ngram_range':[1,2],'min_df':2,'sublinear_tf':True,'max_iter':1500},
     'bilstm':{'embedding_dim':128,'hidden_dim':128,'dropout':0.3,'max_vocab':30000,
               'min_frequency':2,'max_length':128,'epochs':12,'batch_size':64,'learning_rate':0.001,
               'weight_decay':0.01,'patience':3,'grad_accumulation':1,'weighted_bce':False},
     'phobert':{'checkpoint':'vinai/phobert-base-v2','requested_revision':'main','max_length':128,
                'epochs':6,'batch_size':16,'learning_rate':2e-5,'weight_decay':0.01,
                'patience':2,'grad_accumulation':2,'weighted_bce':False,'dropout':0.1},
     'threshold_grid':[round(x/100,2) for x in range(5,96,5)],
     'threshold_tie_break':'Closest to 0.5, then larger threshold',
     'no_positive_label_threshold':1.000001,
     'postprocessing':'No forced top-1, no forced neutral, no neutral exclusivity'}
cfg_hash=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()[:12]
RUN_ID=DATA_FINGERPRINT[:12]+'_'+cfg_hash
RESULTS=PUBLIC/'results'/RUN_ID
MODELS=PRIVATE/'models'/RUN_ID
for p in [RESULTS,MODELS]:p.mkdir(parents=True,exist_ok=True)
write_json(RESULTS/'experiment_config.json',CFG)
write_json(RESULTS/'data_protocol.json',protocol)
write_json(PUBLIC/'latest_run.json',{'run_id':RUN_ID,'results_relative':str(RESULTS.relative_to(PROJECT_DIR)),
                                  'data_fingerprint':DATA_FINGERPRINT})
def load_split(split):
    path=PRIVATE/'prepared'/f'{split}.csv'
    if sha_file(path)!=protocol['prepared_sha256'][split]:
        raise ValueError(f'File {split} đã đổi sau tiền xử lý; chạy lại notebook 1 và không trộn kết quả cũ.')
    f=pd.read_csv(path,dtype={'sample_id':str},keep_default_na=False)
    lists=f['labels'].map(json.loads)
    y=np.zeros((len(f),28),dtype=np.int64)
    for i,ls in enumerate(lists):y[i,ls]=1
    return f,y
train_df,y_train=load_split('train');val_df,y_val=load_split('val')
# Không nạp dữ liệu test để chọn mô hình hoặc tối ưu ngưỡng trong notebook giữa kỳ.
train_counts=y_train.sum(axis=0)
assert (train_counts>0).all()
tiers_meta=json.loads((PUBLIC/'protocol'/'frequency_tiers.json').read_text())
TIERS=np.asarray(tiers_meta['tiers'])
assert tiers_meta['labels']==LABELS and tiers_meta['train_counts']==train_counts.tolist()
random.seed(CFG['seed']);np.random.seed(CFG['seed'])
print('Run ID:',RUN_ID,'| train:',len(train_df),'| validation:',len(val_df))
print('Test chỉ được kiểm tra cấu trúc ở notebook 1; notebook này không đánh giá test.')

# %% 3 Metric chung và lưu xác suất trước khi nhị phân hóa
def evaluate(y,p,threshold=0.5):
    p=np.asarray(p,dtype=np.float64)
    assert p.shape==y.shape and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    pred=(p>=threshold).astype(np.int64)
    positive_rows=y.sum(axis=1)>0
    return {'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),
            'hamming_loss':float(hamming_loss(y,pred)),
            'lrap':float(label_ranking_average_precision_score(y[positive_rows],p[positive_rows])) if positive_rows.any() else None,
            'lrap_excluded_zero_cardinality':int((~positive_rows).sum()),
            'empty_prediction_rate':float((pred.sum(axis=1)==0).mean())}
def per_label_table(y,p,threshold=0.5):
    precision,recall,f1,support=precision_recall_fscore_support(y,p>=threshold,average=None,zero_division=0)
    return pd.DataFrame({'label_id':range(28),'label':LABELS,'precision':precision,'recall':recall,
                         'f1':f1,'validation_support':support,'train_count':train_counts,'tier':TIERS})
def environment():
    packages={}
    for p in ['numpy','pandas','scikit-learn','scipy','matplotlib','torch','transformers','py-vncorenlp','huggingface-hub']:
        try:packages[p]=version(p)
        except PackageNotFoundError:pass
    info={'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),
          'cpu_count':os.cpu_count(),'packages':packages,'seed':CFG['seed']}
    if 'torch' in sys.modules:
        info.update({'torch_device':str(DEVICE),'cuda_available':torch.cuda.is_available(),
                     'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     'cuda_runtime':torch.version.cuda,'cpu_threads':torch.get_num_threads()})
    return info
def save_result(name,p,meta):
    folder=RESULTS/name;folder.mkdir(parents=True,exist_ok=True)
    # Lưu điểm số liên tục trước mọi phép nhị phân hóa.
    np.savez_compressed(folder/'validation_probabilities.npz',sample_id=val_df.sample_id.to_numpy(dtype=str),
                        y_true=y_val.astype(np.uint8),probability=p.astype(np.float32),
                        label_names=np.asarray(LABELS,dtype=str),data_fingerprint=np.asarray(DATA_FINGERPRINT),
                        label_cardinality=y_val.sum(axis=1))
    scores=evaluate(y_val,p)
    per_label_table(y_val,p).to_csv(folder/'per_label_fixed.csv',index=False)
    meta.update({'model':name,'split':'validation','status':'completed','metrics':scores,
                 'data_fingerprint':DATA_FINGERPRINT,'environment':environment(),
                 'created_utc':datetime.now(timezone.utc).isoformat()})
    write_json(folder/'run_metadata.json',meta)
    print(name,scores)
    return p,meta
def completed_result(name):
    folder=RESULTS/name
    if not RESUME or not (folder/'run_metadata.json').is_file() or not (folder/'validation_probabilities.npz').is_file():
        return None
    meta=json.loads((folder/'run_metadata.json').read_text())
    if meta.get('status')!='completed' or meta['data_fingerprint']!=DATA_FINGERPRINT:return None
    with np.load(folder/'validation_probabilities.npz',allow_pickle=False) as a:
        assert np.array_equal(a['sample_id'],val_df.sample_id.to_numpy(dtype=str))
        assert np.array_equal(a['y_true'],y_val) and a['label_names'].tolist()==LABELS
        p=a['probability'].copy()
    print('Dùng lại lần chạy hoàn tất:',name)
    return p,meta
PREDICTIONS={}; METADATA={}

# %% 4 TF IDF và One vs Rest Logistic Regression
def train_tfidf():
    cached=completed_result('tfidf_lr')
    if cached:return cached
    c=CFG['tfidf'];start=time.perf_counter()
    vectorizer=TfidfVectorizer(lowercase=True,ngram_range=tuple(c['ngram_range']),min_df=c['min_df'],
                              max_features=c['max_features'],sublinear_tf=c['sublinear_tf'],
                              token_pattern=r'(?u)\b\w+\b|[^\w\s]',dtype=np.float64)
    # fit chỉ trên train; validation chỉ được transform.
    tick=time.perf_counter();X_train=vectorizer.fit_transform(train_df.text);feature_seconds=time.perf_counter()-tick
    X_val=vectorizer.transform(val_df.text)
    records=[];best=None
    for c_value in c['C_candidates']:
        clf=OneVsRestClassifier(LogisticRegression(C=c_value,class_weight=c['class_weight'],
                                solver='liblinear',max_iter=c['max_iter'],random_state=CFG['seed']),n_jobs=1)
        tick=time.perf_counter()
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
            warnings.simplefilter('always');clf.fit(X_train,y_train)
        elapsed=time.perf_counter()-tick
        p=clf.predict_proba(X_val);score=evaluate(y_val,p)['macro_f1']
        row={'C':c_value,'val_macro_f1_fixed':score,'fit_seconds':elapsed,
             'max_iterations_observed':max(int(e.n_iter_.max()) for e in clf.estimators_),
             'warnings':[str(w.message) for w in caught]}
        records.append(row);print(row)
        # C tăng dần; hòa thì giữ cấu hình có C nhỏ hơn.
        if best is None or score>best[0]+1e-12:best=(score,clf,p,c_value,elapsed)
    _,clf,p,c_value,fit_seconds=best
    joblib.dump({'vectorizer':vectorizer,'classifier':clf,'label_names':LABELS,
                 'data_fingerprint':DATA_FINGERPRINT},MODELS/'tfidf_lr.joblib')
    write_json(RESULTS/'tfidf_search.json',records)
    meta={'selected_C':c_value,'selection_rule':'Max validation Macro-F1 at 0.5; ties prefer smaller C',
          'n_parameters':int(sum(e.coef_.size+e.intercept_.size for e in clf.estimators_)),
          'trainable_parameters':int(sum(e.coef_.size+e.intercept_.size for e in clf.estimators_)),
          'vocabulary_size':len(vectorizer.vocabulary_),
          'training_seconds':feature_seconds+fit_seconds,'feature_fit_seconds':feature_seconds,
          'classifier_fit_seconds':fit_seconds,'selection_wall_seconds':time.perf_counter()-start,
          'time_definition':'training_seconds = train TF-IDF fit_transform + selected classifier fit; validation and other candidates excluded',
          'device':'CPU','class_weight':c['class_weight']}
    return save_result('tfidf_lr',p,meta)
PREDICTIONS['tfidf_lr'],METADATA['tfidf_lr']=train_tfidf()

# %% 5 Thiết bị và hàm huấn luyện neural có checkpoint
if RUN_BILSTM or RUN_PHOBERT:
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from torch import nn
    from torch.utils.data import Dataset,DataLoader
    from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if DEVICE.type=='cpu' and not ALLOW_CPU_NEURAL:
        raise RuntimeError('Chưa có GPU. Trên Colab chọn Runtime > Change runtime type > T4 GPU, rồi chạy lại. '
                           'Baseline TF-IDF đã được lưu. Chỉ bật ALLOW_CPU_NEURAL=True nếu chấp nhận chạy neural trên CPU.')
    print('Thiết bị neural:',DEVICE,torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else platform.processor())
    torch.manual_seed(CFG['seed'])
    if DEVICE.type=='cuda':torch.cuda.manual_seed_all(CFG['seed'])
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def seed_neural(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def sync_device():
    if DEVICE.type=='cuda':torch.cuda.synchronize()

def predict_neural(model,loader):
    model.eval();blocks=[]
    with torch.no_grad():
        for inputs,_ in loader:
            logits=model(**{k:v.to(DEVICE) for k,v in inputs.items()})
            blocks.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(blocks)

def fit_neural(name,model,train_set,val_set,collate,extra):
    c=CFG[name];folder=MODELS/name;folder.mkdir(parents=True,exist_ok=True)
    model=model.to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
    steps_epoch=math.ceil(math.ceil(len(train_set)/c['batch_size'])/c['grad_accumulation'])
    total_steps=steps_epoch*c['epochs'];warmup=max(1,int(total_steps*.1))
    def lr_lambda(step):
        if name!='phobert':return 1.0
        return (step+1)/warmup if step<warmup else max(0.,(total_steps-step)/max(1,total_steps-warmup))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda)
    weight=torch.tensor((len(y_train)-train_counts)/train_counts,dtype=torch.float32,device=DEVICE) if c['weighted_bce'] else None
    criterion=nn.BCEWithLogitsLoss(pos_weight=weight)
    amp_enabled=DEVICE.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp_enabled)
    val_loader=DataLoader(val_set,batch_size=c['batch_size'],shuffle=False,collate_fn=collate,num_workers=0)
    start_epoch=0;best_score=-1.;best_epoch=0;bad_epochs=0;history=[];training_seconds=0.;wall_seconds=0.
    last_path=folder/'last.pt';best_path=folder/'best.pt'
    if RESUME and last_path.is_file():
        # Chỉ tải checkpoint do chính notebook tạo trong thư mục riêng tư.
        state=torch.load(last_path,map_location='cpu',weights_only=False)
        if state['data_fingerprint']!=DATA_FINGERPRINT or state['config_hash']!=cfg_hash:
            raise ValueError('Checkpoint không khớp dữ liệu/cấu hình')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for values in optimizer.state.values():
            for k,v in values.items():
                if torch.is_tensor(v):values[k]=v.to(DEVICE)
        scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        start_epoch=state['epoch'];best_score=state['best_score'];best_epoch=state['best_epoch']
        bad_epochs=state['bad_epochs'];history=state['history'];training_seconds=state['training_seconds'];wall_seconds=state['wall_seconds']
        print(name,'tiếp tục sau epoch',start_epoch)
    for epoch in range(start_epoch,c['epochs']):
        if bad_epochs>=c['patience']:break
        # Seed theo epoch cho phép tiếp tục sau gián đoạn tại ranh giới epoch.
        seed_neural(CFG['seed']+epoch)
        generator=torch.Generator().manual_seed(CFG['seed']+epoch)
        loader=DataLoader(train_set,batch_size=c['batch_size'],shuffle=True,generator=generator,
                          collate_fn=collate,num_workers=0)
        sync_device();epoch_wall=time.perf_counter();tick=time.perf_counter()
        model.train();optimizer.zero_grad(set_to_none=True);loss_sum=0.;seen=0
        for batch_index,(inputs,labels) in enumerate(loader):
            inputs={k:v.to(DEVICE) for k,v in inputs.items()};labels=labels.to(DEVICE)
            with torch.autocast(device_type=DEVICE.type,enabled=amp_enabled):
                logits=model(**inputs);loss=criterion(logits,labels)
            if not torch.isfinite(loss):raise FloatingPointError(f'{name}: loss NaN/Inf')
            # Nhóm accumulation cuối có thể ngắn hơn cấu hình.
            group_start=(batch_index//c['grad_accumulation'])*c['grad_accumulation']
            group_size=min(c['grad_accumulation'],len(loader)-group_start)
            scaler.scale(loss/group_size).backward()
            if (batch_index+1)%c['grad_accumulation']==0 or batch_index+1==len(loader):
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
                if scaler.get_scale()>=old_scale:scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum+=float(loss.detach())*len(labels);seen+=len(labels)
        sync_device();epoch_train_seconds=time.perf_counter()-tick;training_seconds+=epoch_train_seconds
        p=predict_neural(model,val_loader);scores=evaluate(y_val,p)
        with torch.no_grad():
            logits_from_p=torch.logit(torch.tensor(p.clip(1e-7,1-1e-7),device=DEVICE))
            val_loss=float(criterion(logits_from_p,torch.tensor(y_val,dtype=torch.float32,device=DEVICE)))
        score=scores['macro_f1']
        if score>best_score+1e-12:
            best_score=score;best_epoch=epoch+1;bad_epochs=0
            torch.save({'model':model.state_dict(),'epoch':best_epoch,'data_fingerprint':DATA_FINGERPRINT,
                        'config_hash':cfg_hash,'label_names':LABELS},best_path)
        else:bad_epochs+=1
        sync_device();wall_seconds+=time.perf_counter()-epoch_wall
        row={'epoch':epoch+1,'train_loss':loss_sum/seen,'val_loss':val_loss,
             'val_macro_f1':score,'val_micro_f1':scores['micro_f1'],'epoch_train_seconds':epoch_train_seconds}
        history.append(row);print(name,row,flush=True)
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                    'scaler':scaler.state_dict(),'epoch':epoch+1,'best_score':best_score,'best_epoch':best_epoch,
                    'bad_epochs':bad_epochs,'history':history,'training_seconds':training_seconds,'wall_seconds':wall_seconds,
                    'data_fingerprint':DATA_FINGERPRINT,'config_hash':cfg_hash},last_path)
        pd.DataFrame(history).to_csv(RESULTS/f'{name}_history.csv',index=False)
    best=torch.load(best_path,map_location=DEVICE,weights_only=False);model.load_state_dict(best['model'])
    p=predict_neural(model,val_loader)
    n_params=sum(x.numel() for x in model.parameters());n_trainable=sum(x.numel() for x in model.parameters() if x.requires_grad)
    extra.update({'selected_epoch':best_epoch,'epochs_executed':len(history),'n_parameters':n_params,
                  'trainable_parameters':n_trainable,'training_seconds':training_seconds,'training_and_validation_seconds':wall_seconds,
                  'device':str(DEVICE),'pos_weight':weight.detach().cpu().tolist() if weight is not None else None,
                  'selection_rule':'Max validation Macro-F1 at 0.5; ties keep earlier epoch',
                  'time_definition':'Sum of completed epoch training loops incl. data loading, forward/backward/optimizer; validation/checkpoint time excluded',
                  'training_config':c,'best_checkpoint_sha256':sha_file(best_path)})
    result=save_result(name,p,extra)
    del model,optimizer;gc.collect()
    if DEVICE.type=='cuda':torch.cuda.empty_cache()
    return result

# %% 6 BiLSTM với vocabulary chỉ học từ train
def word_tokens(text):
    # Token thống nhất: từ Unicode và dấu câu/emoji; chuyển chữ thường ở tầng biểu diễn.
    return re.findall(r'(?u)\b\w+\b|[^\w\s]',text.lower())

if RUN_BILSTM or RUN_PHOBERT:
    class ListDataset(Dataset):
        def __init__(self,records,y):self.records=records;self.y=y
        def __len__(self):return len(self.y)
        def __getitem__(self,i):return self.records[i],self.y[i]

    class BiLSTM(nn.Module):
        def __init__(self,vocab_size,embedding_dim=128,hidden_dim=128,dropout=.3,n_labels=28):
            super().__init__()
            self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
            self.input_dropout=nn.Dropout(dropout)
            self.rnn=nn.LSTM(embedding_dim,hidden_dim,batch_first=True,bidirectional=True)
            self.dropout=nn.Dropout(dropout);self.head=nn.Linear(hidden_dim*2,n_labels)
        def forward(self,input_ids,lengths):
            embedded=self.input_dropout(self.embedding(input_ids))
            packed=pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
            _,(h,_)=self.rnn(packed)
            return self.head(self.dropout(torch.cat([h[-2],h[-1]],dim=1)))

def collate_bilstm(batch):
    seqs=[torch.tensor(x,dtype=torch.long) for x,_ in batch]
    return {'input_ids':pad_sequence(seqs,batch_first=True,padding_value=0),
            'lengths':torch.tensor([len(x) for x in seqs])},torch.tensor(np.stack([y for _,y in batch]),dtype=torch.float32)

def train_bilstm():
    cached=completed_result('bilstm')
    if cached:return cached
    seed_neural(CFG['seed']);c=CFG['bilstm'];tick=time.perf_counter()
    counts=Counter(t for text in train_df.text for t in word_tokens(text))
    ranked=sorted(((w,n) for w,n in counts.items() if n>=c['min_frequency']),key=lambda x:(-x[1],x[0]))
    vocab={'<PAD>':0,'<UNK>':1}
    vocab.update({word:i+2 for i,(word,_) in enumerate(ranked[:c['max_vocab']-2])})
    def encode(text):return [vocab.get(t,1) for t in word_tokens(text)[:c['max_length']]] or [1]
    tr=[encode(x) for x in train_df.text];va=[encode(x) for x in val_df.text]
    write_json(MODELS/'bilstm_vocabulary.json',vocab)
    model=BiLSTM(len(vocab),c['embedding_dim'],c['hidden_dim'],c['dropout'])
    extra={'vocabulary_size':len(vocab),'preprocessing_seconds':time.perf_counter()-tick,
           'train_truncation_rate':float(np.mean([len(word_tokens(x))>c['max_length'] for x in train_df.text])),
           'val_truncation_rate':float(np.mean([len(word_tokens(x))>c['max_length'] for x in val_df.text])),
           'tokenization':'Unicode word and punctuation tokens; lowercase; vocabulary fit on train only'}
    return fit_neural('bilstm',model,ListDataset(tr,y_train),ListDataset(va,y_val),collate_bilstm,extra)
if RUN_BILSTM:
    PREDICTIONS['bilstm'],METADATA['bilstm']=train_bilstm()
else:print('BiLSTM chưa chạy trong phiên này (RUN_BILSTM=False).')

# %% 7 Tách từ bằng VnCoreNLP và fine tune PhoBERT
if RUN_BILSTM or RUN_PHOBERT:
    class PhoBERTHead(nn.Module):
        def __init__(self,encoder,dropout=.1,n_labels=28):
            super().__init__();self.encoder=encoder;self.dropout=nn.Dropout(dropout)
            self.head=nn.Linear(encoder.config.hidden_size,n_labels)
        def forward(self,input_ids,attention_mask):
            hidden=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state[:,0]
            return self.head(self.dropout(hidden))

def segment_phobert():
    import py_vncorenlp
    if shutil.which('java') is None:
        raise RuntimeError('VnCoreNLP cần Java. Colab thường có Java; kiểm tra bằng !java -version trước khi tiếp tục.')
    java_root=Path(shutil.which('java')).resolve().parent.parent
    if not os.environ.get('JAVA_HOME') and (java_root/'lib'/'server'/'libjvm.so').is_file():
        os.environ['JAVA_HOME']=str(java_root)
    if shutil.which('javac') is None and not os.environ.get('JAVA_HOME'):
        raise RuntimeError('Không tìm thấy JDK/JAVA_HOME. Trên Colab chạy !apt-get -qq install openjdk-17-jdk-headless rồi chạy lại ô này.')
    resources=PRIVATE/'resources'/'vncorenlp';resources.mkdir(parents=True,exist_ok=True)
    saved_cwd=Path.cwd()
    try:
        if not list(resources.glob('*.jar')):py_vncorenlp.download_model(save_dir=str(resources))
        resource_hash={str(p.relative_to(resources)):sha_file(p) for p in sorted(resources.rglob('*')) if p.is_file()}
        if not resource_hash:raise RuntimeError('Tải tài nguyên VnCoreNLP không thành công')
        signature=hashlib.sha256(json.dumps({'resources':resource_hash,'version':version('py-vncorenlp'),
                                             'data':DATA_FINGERPRINT},sort_keys=True).encode()).hexdigest()
        cache=PRIVATE/'cache'/('segmented_'+signature[:16]);cache.mkdir(parents=True,exist_ok=True)
        segmenter=None;output={}
        for split,frame in [('train',train_df),('val',val_df)]:
            file=cache/f'{split}.json'
            if file.is_file():
                obj=json.loads(file.read_text());assert obj['ids']==frame.sample_id.tolist()
                output[split]=obj['text'];continue
            if segmenter is None:segmenter=py_vncorenlp.VnCoreNLP(annotators=['wseg'],save_dir=str(resources))
            texts=[]
            for i,text in enumerate(frame.text):
                segmented=' '.join(segmenter.word_segment(text))
                if not segmented.strip():raise ValueError(f'Tách từ rỗng ở {split}, ID {frame.sample_id.iloc[i]}')
                texts.append(segmented)
                if (i+1)%1000==0:print('Tách từ',split,i+1,'/',len(frame),flush=True)
            write_json(file,{'ids':frame.sample_id.tolist(),'text':texts});output[split]=texts
        return output,{'resource_sha256':resource_hash,'segmentation_signature':signature,'package_version':version('py-vncorenlp')}
    finally:
        os.chdir(saved_cwd)  # Một số phiên bản wrapper thay đổi thư mục làm việc.

def train_phobert():
    cached=completed_result('phobert')
    if cached:return cached
    from transformers import AutoTokenizer,AutoModel,DataCollatorWithPadding
    from huggingface_hub import model_info
    seed_neural(CFG['seed']);c=CFG['phobert'];tick=time.perf_counter()
    # Giải quyết tên nhánh thành commit cụ thể và giữ nguyên ở các lần resume.
    revision_file=MODELS/'phobert_revision.json'
    if revision_file.is_file():revision=json.loads(revision_file.read_text())['resolved_revision']
    else:
        revision=model_info(c['checkpoint'],revision=c['requested_revision']).sha
        if not revision:raise RuntimeError('Không xác định được commit checkpoint')
        write_json(revision_file,{'checkpoint':c['checkpoint'],'resolved_revision':revision})
    segmented,segment_meta=segment_phobert()
    tokenizer=AutoTokenizer.from_pretrained(c['checkpoint'],revision=revision,use_fast=False)
    encoder=AutoModel.from_pretrained(c['checkpoint'],revision=revision)
    assert c['max_length']<=tokenizer.model_max_length
    encoded={};truncation={}
    for s,texts in segmented.items():
        full=tokenizer(texts,add_special_tokens=True,truncation=False,return_attention_mask=False)
        truncation[s]=float(np.mean([len(ids)>c['max_length'] for ids in full['input_ids']]))
        batch=tokenizer(texts,truncation=True,max_length=c['max_length'],padding=False,return_token_type_ids=False)
        encoded[s]=[{k:batch[k][i] for k in ['input_ids','attention_mask']} for i in range(len(texts))]
    padder=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8,return_tensors='pt')
    def collate(batch):
        records=padder([x for x,_ in batch])
        return {k:records[k] for k in ['input_ids','attention_mask']},torch.tensor(np.stack([y for _,y in batch]),dtype=torch.float32)
    tokenizer.save_pretrained(MODELS/'phobert_tokenizer')
    encoder.config.save_pretrained(MODELS/'phobert_encoder_config')
    extra={'checkpoint':c['checkpoint'],'resolved_revision':revision,'segmentation':segment_meta,
           'preprocessing_and_download_seconds':time.perf_counter()-tick,
           'train_truncation_rate':truncation['train'],'val_truncation_rate':truncation['val'],
           'tokenization':'VnCoreNLP word segmentation then PhoBERT BPE; no emoji replacement; record segmenter transformations'}
    model=PhoBERTHead(encoder,c['dropout'])
    assert all(p.requires_grad for p in model.encoder.parameters()),'Backbone phải được fine tune'
    return fit_neural('phobert',model,ListDataset(encoded['train'],y_train),ListDataset(encoded['val'],y_val),collate,extra)
if RUN_PHOBERT:
    PREDICTIONS['phobert'],METADATA['phobert']=train_phobert()
else:print('PhoBERT chưa chạy trong phiên này (RUN_PHOBERT=False).')

# %% 8 So sánh các mô hình đã hoàn tất và kiểm tra đủ ba mô hình
# Đọc lại kết quả hoàn tất có cùng fingerprint, không trộn các protocol.
for name in ['tfidf_lr','bilstm','phobert']:
    if name not in PREDICTIONS:
        cached=completed_result(name)
        if cached:PREDICTIONS[name],METADATA[name]=cached
rows=[]
for name in ['tfidf_lr','bilstm','phobert']:
    if name in METADATA:
        m=METADATA[name]
        rows.append({'model':name,'status':'completed',**m['metrics'],'parameters':m['n_parameters'],
                     'training_seconds':m['training_seconds'],'device':m['device']})
    else:rows.append({'model':name,'status':'not_run'})
comparison=pd.DataFrame(rows);comparison.to_csv(RESULTS/'model_comparison_fixed.csv',index=False)
display(comparison)
# Secondary view: 27 emotions, excluding neutral, while retaining all validation rows.
emotion_rows=[]
for name,p in PREDICTIONS.items():
    emotion_rows.append({'model':name,'label_scope':'27_emotions_without_neutral',
                         'n_rows':len(y_val),**evaluate(y_val[:,:27],p[:,:27])})
pd.DataFrame(emotion_rows).to_csv(RESULTS/'model_comparison_27_emotions.csv',index=False)
write_json(RESULTS/'status.json',{'midterm_models_complete':all(n in PREDICTIONS for n in ['tfidf_lr','bilstm','phobert']),
           'completed_models':list(PREDICTIONS),'missing_models':[n for n in ['tfidf_lr','bilstm','phobert'] if n not in PREDICTIONS],
           'test_evaluated':False,'split_provenance_confirmed':False if protocol['split_mode']=='provided_clean' else True})
plt.rcParams.update({'font.family':'DejaVu Sans','figure.dpi':130})
available=comparison.loc[comparison.status.eq('completed')]
available.set_index('model')[['macro_f1','micro_f1']].plot.bar(figsize=(8,4),rot=0)
plt.ylim(0,1);plt.ylabel('F1');plt.title('Validation tại ngưỡng 0.5')
plt.tight_layout();plt.savefig(RESULTS/'model_comparison.png',bbox_inches='tight');plt.show();plt.close()
for name in ['bilstm','phobert']:
    history_file=RESULTS/f'{name}_history.csv'
    if history_file.exists():
        h=pd.read_csv(history_file);fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        axes[0].plot(h.epoch,h.train_loss,label='train');axes[0].plot(h.epoch,h.val_loss,label='validation');axes[0].legend()
        axes[0].set_title('BCE loss');axes[1].plot(h.epoch,h.val_macro_f1,label='Macro-F1');axes[1].plot(h.epoch,h.val_micro_f1,label='Micro-F1');axes[1].legend()
        fig.suptitle(name);plt.tight_layout();plt.savefig(RESULTS/f'{name}_learning_curve.png',bbox_inches='tight');plt.show();plt.close()

# %% 9 Năm câu hỏi giữa kỳ và khảo sát ngưỡng chỉ trên validation
style=pd.read_csv(PUBLIC/'eda'/'val_text_features.csv',dtype={'sample_id':str}).set_index('sample_id').loc[val_df.sample_id].reset_index()
assert style.sample_id.tolist()==val_df.sample_id.tolist()
pair_list=pd.read_csv(PUBLIC/'eda'/'train_label_pairs.csv').head(10)
frequency_rows=[];style_rows=[];pair_rows=[];threshold_rows=[];tier_rows=[];card_rows=[]
for name,p in PREDICTIONS.items():
    per=per_label_table(y_val,p)
    rho,pvalue=spearmanr(train_counts,per.f1.to_numpy())
    frequency_rows.append({'model':name,'spearman_rho':float(rho) if np.isfinite(rho) else None,
                           'descriptive_p_value':float(pvalue) if np.isfinite(pvalue) else None,'n_labels':28})
    plt.figure(figsize=(7,4));plt.scatter(train_counts,per.f1,c=[{'head':'#236A91','mid':'#66A5AD','tail':'#D8A657'}[t] for t in TIERS])
    for i in np.argsort(per.f1.to_numpy())[[0,-1]]:plt.annotate(LABELS[i],(train_counts[i],per.f1.iloc[i]))
    plt.xlabel('Tần suất train');plt.ylabel('F1 validation');plt.ylim(0,1);plt.title(name)
    plt.tight_layout();plt.savefig(RESULTS/f'{name}_frequency_vs_f1.png',bbox_inches='tight');plt.close()
    for feature in ['short','emoji_heavy','teencode']:
        flag=style[feature].astype(str).str.lower().eq('true').to_numpy()
        for positive in [True,False]:
            mask=flag if positive else ~flag
            if mask.any():style_rows.append({'model':name,'feature':feature,'present':positive,'n':int(mask.sum()),**evaluate(y_val[mask],p[mask])})
    pred=p>=.5
    for r in pair_list.itertuples():
        a,b=LABELS.index(r.label_a),LABELS.index(r.label_b)
        truth_pair=(y_val[:,a]==1)&(y_val[:,b]==1);pred_pair=pred[:,a]&pred[:,b]
        tp=int((truth_pair&pred_pair).sum());ntrue=int(truth_pair.sum());npred=int(pred_pair.sum())
        pair_rows.append({'model':name,'label_a':r.label_a,'label_b':r.label_b,'train_pair_support':r.train_cooccurrence,
                          'val_true_pair_support':ntrue,'val_predicted_pair_count':npred,'val_pair_tp':tp,
                          'pair_precision':tp/npred if npred else 0.,'pair_recall':tp/ntrue if ntrue else None})
    for threshold in CFG['threshold_grid']:
        threshold_rows.append({'model':name,'threshold':threshold,**evaluate(y_val,p,threshold)})
    for tier in ['head','mid','tail']:
        mask=TIERS==tier;tier_rows.append({'model':name,'tier':tier,'n_labels':int(mask.sum()),
            'macro_f1':float(f1_score(y_val[:,mask],pred[:,mask],average='macro',zero_division=0))})
    for group in ['0','1','2','3','>=4']:
        cards=y_val.sum(axis=1);mask=cards>=4 if group=='>=4' else cards==int(group)
        if mask.any():card_rows.append({'model':name,'true_cardinality':group,'n':int(mask.sum()),**evaluate(y_val[mask],p[mask])})
    per.sort_values(['f1','label']).to_csv(RESULTS/name/'label_f1_ranked.csv',index=False)
for filename,records in [('frequency_performance.csv',frequency_rows),('style_performance.csv',style_rows),
                         ('pair_preservation.csv',pair_rows),('threshold_sensitivity.csv',threshold_rows),
                         ('tier_performance.csv',tier_rows),('cardinality_performance.csv',card_rows)]:
    pd.DataFrame(records).to_csv(RESULTS/filename,index=False)
th=pd.DataFrame(threshold_rows)
plt.figure(figsize=(9,3.5))
for name,g in th.groupby('model'):plt.plot(g.threshold,g.macro_f1,marker='.',label=name)
plt.axvline(.5,color='grey',linestyle='--');plt.xlabel('Ngưỡng');plt.ylabel('Macro-F1 validation');plt.legend()
plt.tight_layout();plt.savefig(RESULTS/'threshold_sensitivity.png',bbox_inches='tight');plt.show();plt.close()
if 'bilstm' in PREDICTIONS and 'phobert' in PREDICTIONS:
    sp=pd.DataFrame(style_rows);a=sp.query("model=='bilstm'");b=sp.query("model=='phobert'")
    delta=a.merge(b,on=['feature','present','n'],suffixes=('_bilstm','_phobert'))
    delta['delta_macro_f1']=delta.macro_f1_phobert-delta.macro_f1_bilstm
    delta['delta_micro_f1']=delta.micro_f1_phobert-delta.micro_f1_bilstm
    delta.to_csv(RESULTS/'phobert_minus_bilstm_by_style.csv',index=False)
else:print('Câu hỏi PhoBERT so với BiLSTM đang chờ đủ kết quả hai mô hình.')

# %% 10 Danh sách false negatives và false positives có ID để rà soát
for name,p in PREDICTIONS.items():
    pred=p>=.5;audits=[]
    for error_type,mask in [('FN',(y_val==1)&(~pred)),('FP',(y_val==0)&pred)]:
        positions=np.argwhere(mask)
        if len(positions)==0:continue
        rng=np.random.default_rng(CFG['seed']);chosen=positions[rng.permutation(len(positions))[:20]]
        for row,label in chosen:
            audits.append({'sample_id':val_df.sample_id.iloc[row],'error_type':error_type,'label_id':int(label),
                           'label':LABELS[label],'probability':float(p[row,label]),'threshold':.5,
                           'true_label_ids':json.dumps(np.flatnonzero(y_val[row]).tolist()),
                           'predicted_label_ids':json.dumps(np.flatnonzero(pred[row]).tolist()),
                           'true_cardinality':int(y_val[row].sum()),'review_status':'pending_human_review',
                           'cause_hypothesis':'','evidence_note':''})
    audit_frame=pd.DataFrame(audits)
    audit_path=RESULTS/name/'error_audit_20fn_20fp.csv'
    if audit_path.is_file() and len(audit_frame):
        old=pd.read_csv(audit_path,dtype={'sample_id':str},keep_default_na=False)
        keys=['sample_id','error_type','label_id']
        notes=['review_status','cause_hypothesis','evidence_note']
        if all(col in old for col in keys+notes):
            old=old[keys+notes].drop_duplicates(keys).rename(columns={n:n+'_previous' for n in notes})
            audit_frame=audit_frame.merge(old,on=keys,how='left',validate='one_to_one')
            for n in notes:
                previous=audit_frame[n+'_previous']
                audit_frame[n]=previous.where(previous.notna() & previous.ne(''),audit_frame[n])
                audit_frame=audit_frame.drop(columns=n+'_previous')
    audit_frame.to_csv(audit_path,index=False)
    if len(audit_frame):
        private_audit=audit_frame.merge(val_df[['sample_id','text']],on='sample_id',how='left',validate='many_to_one')
        private_audit.to_csv(PRIVATE/f'{RUN_ID}_{name}_error_review_with_text.csv',index=False)
    # Xuất tự động là danh sách ứng viên; chưa được tính là đã đọc và phân tích thủ công.
    per=per_label_table(y_val,p)
    per['false_negative']=((y_val==1)&(~pred)).sum(axis=0);per['false_positive']=((y_val==0)&pred).sum(axis=0)
    per.to_csv(RESULTS/name/'label_error_counts.csv',index=False)
print('Đã tạo danh sách lỗi để rà soát. Điền nguyên nhân và bằng chứng sau khi đọc văn bản riêng tư.')

# %% 11 Chọn kiến trúc neural cho Final và chuẩn bị ngưỡng trên validation
def choose_threshold(scores,grid):
    best=max(scores);candidates=[float(t) for t,s in zip(grid,scores) if abs(s-best)<=1e-12]
    return min(candidates,key=lambda t:(round(abs(t-.5),10),-t))

if all(name in PREDICTIONS for name in ['bilstm','phobert']):
    # Khi hai kiến trúc hòa, giữ BiLSTM theo thứ tự ưu tiên khai báo trước.
    winner=max(['bilstm','phobert'],key=lambda n:METADATA[n]['metrics']['macro_f1'])
    p=PREDICTIONS[winner];grid=CFG['threshold_grid']
    global_threshold=choose_threshold([evaluate(y_val,p,t)['macro_f1'] for t in grid],grid)
    per_label=[]
    for j in range(28):
        if y_val[:,j].sum()==0:per_label.append(CFG['no_positive_label_threshold']);continue
        fs=[f1_score(y_val[:,j],p[:,j]>=t,zero_division=0) for t in grid]
        per_label.append(choose_threshold(fs,grid))
    threshold_config={'status':'validation_selected_not_final_test_freeze','model':winner,'data_fingerprint':DATA_FINGERPRINT,
                      'checkpoint_sha256':METADATA[winner]['best_checkpoint_sha256'],'labels':LABELS,
                      'fixed':.5,'global':global_threshold,'per_label':per_label,'grid':grid,
                      'comparison':'>=','tie_break':CFG['threshold_tie_break'],
                      'absent_label_policy':'threshold=1.000001 so no positives predicted',
                      'architecture_selection':'validation Macro-F1 at 0.5; exact ties prefer BiLSTM',
                      'postprocessing':CFG['postprocessing'],'test_used':False}
    write_json(RESULTS/'final_rq1_validation_plan.json',threshold_config)
    np.savez_compressed(RESULTS/'rq1_validation_predictions.npz',sample_id=val_df.sample_id.to_numpy(dtype=str),
          y_true=y_val.astype(np.uint8),probability=p.astype(np.float32),pred_fixed=(p>=.5).astype(np.uint8),
          pred_global=(p>=global_threshold).astype(np.uint8),pred_per_label=(p>=np.asarray(per_label)).astype(np.uint8),
          label_cardinality=y_val.sum(axis=1),label_names=np.asarray(LABELS,dtype=str),
          data_fingerprint=np.asarray(DATA_FINGERPRINT),metadata_json=np.asarray(json.dumps(threshold_config)))
    pd.DataFrame([{'strategy':s,**evaluate(y_val,p,t)} for s,t in [('fixed',.5),('global',global_threshold),('per_label',np.asarray(per_label))]]).to_csv(RESULTS/'rq1_validation_comparison.csv',index=False)
    print('Kiến trúc neural chọn bằng validation:',winner)
    print('Đây là kết quả chọn ngưỡng trên validation; chưa chứng minh khả năng tổng quát hóa lên test.')
else:print('Chưa chọn mô hình Final vì chưa đủ hai kết quả neural.')

# %% 12 Xuất gói kết quả để hoàn thiện báo cáo
write_json(RESULTS/'execution_environment.json',environment())
requirements=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
(RESULTS/'requirements_actual.txt').write_text(requirements,encoding='utf-8')
archive=PROJECT_DIR/'ViGoEmotions_KetQua_Midterm'
shutil.make_archive(str(archive),'zip',root_dir=PUBLIC)
print('File kết quả:',str(archive)+'.zip')
print('Gói này không chứa raw comment text hoặc bản dữ liệu riêng tư.')
missing=[n for n in ['tfidf_lr','bilstm','phobert'] if n not in PREDICTIONS]
print('Mô hình còn thiếu:',missing if missing else 'Không còn thiếu')
print('Việc còn cần làm: rà lỗi thủ công, xác nhận protocol với yêu cầu lớp, hoàn thiện báo cáo và slides.')
