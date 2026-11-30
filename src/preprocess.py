# %% 1 Cài đặt thư viện
import importlib.util, os, subprocess, sys
if os.environ.get('VIGO_SKIP_INSTALL') != '1':
    packages = {'numpy': 'numpy<3', 'pandas': 'pandas<3', 'sklearn': 'scikit-learn==1.8.0',
                'matplotlib': 'matplotlib<4', 'scipy': 'scipy<2', 'emoji': 'emoji==2.15.0'}
    missing = [pkg for mod, pkg in packages.items() if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])

# %% 2 Kết nối Drive và khai báo thư mục
from pathlib import Path
IN_COLAB = importlib.util.find_spec('google.colab') is not None if importlib.util.find_spec('google') else False
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
DEFAULT_ROOT = '/content/drive/MyDrive/ViGoEmotions' if IN_COLAB else './ViGoEmotions'
PROJECT_DIR = Path(os.environ.get('VIGO_PROJECT_DIR', DEFAULT_ROOT)).expanduser().resolve()
DATA_DIR = Path(os.environ.get('VIGO_DATA_DIR', str(PROJECT_DIR / 'data'))).expanduser().resolve()
PUBLIC = PROJECT_DIR / 'outputs'
PRIVATE = PROJECT_DIR / 'private'
for folder in [DATA_DIR, PUBLIC/'audit', PUBLIC/'eda', PUBLIC/'protocol', PRIVATE/'prepared']:
    folder.mkdir(parents=True, exist_ok=True)
SEED = 42
# Giữ split cung cấp sau kiểm tra và loại bản trùng. Không gọi đây là split đã được phân tầng.
# Chỉ đổi thành 'restratify_all' nếu đã quyết định chia lại TRƯỚC mọi lần huấn luyện.
SPLIT_MODE = 'provided_clean'
print('Thư mục dự án:', PROJECT_DIR)
print('Đặt train.csv, val.csv, test.csv vào:', DATA_DIR)

# %% 3 Định nghĩa nhãn và các hàm kiểm tra
import ast, hashlib, json, platform, re, unicodedata
from collections import Counter
from itertools import combinations
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import emoji
from IPython.display import display

LABELS = ['amusement','excitement','joy','love','desire','optimism','caring','pride',
          'admiration','gratitude','relief','approval','realization','surprise','curiosity',
          'confusion','fear','nervousness','remorse','embarrassment','disappointment',
          'sadness','grief','disgust','anger','annoyance','disapproval','neutral']
LABELS_VI = ['Thích thú','Hào hứng','Niềm vui','Yêu thương','Mong muốn','Lạc quan','Quan tâm',
             'Tự hào','Ngưỡng mộ','Biết ơn','Nhẹ nhõm','Đồng tình','Nhận ra','Ngạc nhiên',
             'Tò mò','Bối rối','Sợ hãi','Lo lắng','Hối hận','Xấu hổ','Thất vọng','Buồn bã',
             'Đau buồn','Ghê tởm','Tức giận','Khó chịu','Phản đối','Trung tính']
MAPPING_SOURCE = 'https://huggingface.co/datasets/uitnlp/vigoemotions'
assert len(LABELS) == len(LABELS_VI) == 28 and LABELS[27] == 'neutral'

def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())

def parse_labels(value):
    # ast.literal_eval đọc literal Python, không thực thi lệnh như eval.
    obj = ast.literal_eval(value)
    if not isinstance(obj, (list, tuple)) or not all(type(x) is int and 0 <= x < 28 for x in obj):
        raise ValueError(f'Định dạng nhãn không hợp lệ: {value!r}')
    return sorted(set(obj)), len(obj) != len(set(obj))

def multilabel_matrix(frame):
    y = np.zeros((len(frame), 28), dtype=np.int64)
    for i, labels in enumerate(frame['label_ids']):
        y[i, labels] = 1
    return y

def find_input(split):
    aliases = {'train':['train.csv','03-train.csv'], 'val':['val.csv','04-val.csv'],
               'test':['test.csv','02-test.csv']}[split]
    hits = [DATA_DIR/name for name in aliases if (DATA_DIR/name).is_file()]
    if len(hits) != 1:
        raise FileNotFoundError(f'Cần đúng một file {split}.csv trong {DATA_DIR}; tìm thấy {hits}. '
                                'Tải ba CSV vào thư mục data rồi chạy lại ô này.')
    return hits[0]

def duplicate_records(frame, field, kind):
    records = []
    for _, group in frame.groupby(field, sort=False):
        if len(group) < 2:
            continue
        records.append({'kind':kind, 'sample_ids':'|'.join(group['id']),
                        'splits':'|'.join(group['source_split']), 'rows':len(group),
                        'cross_split':group['source_split'].nunique() > 1,
                        'conflicting_labels':len({tuple(x) for x in group['label_ids']}) > 1})
    return records

# %% 4 Đọc dữ liệu và báo các bất thường trước khi xử lý
raw = {}; source_meta = {}; repeated = []
for split in ['train','val','test']:
    path = find_input(split)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'id','text','labels'}.issubset(frame.columns):
        raise ValueError(f'{path.name}: thiếu cột id/text/labels')
    frame = frame[['id','text','labels']].copy()
    if frame.apply(lambda col: col.str.strip().eq('')).any().any():
        raise ValueError(f'{path.name}: có ô trống, cần kiểm tra trước khi tiếp tục')
    if frame['id'].duplicated().any():
        raise ValueError(f'{path.name}: ID bị lặp, cần xử lý nguồn')
    parsed = frame['labels'].map(parse_labels)
    frame['label_ids'] = [x[0] for x in parsed]
    for row_no, (r, p) in enumerate(zip(frame.to_dict('records'), parsed), start=2):
        if p[1]:
            repeated.append({'split':split,'sample_id':r['id'],'csv_row':row_no,'raw_labels':r['labels']})
    frame['source_split'] = split
    frame['text_normalized'] = frame['text'].map(normalize_text)
    if frame['text_normalized'].eq('').any():
        raise ValueError('Văn bản trống sau chuẩn hóa')
    frame['neutral_with_other'] = frame['label_ids'].map(lambda x: 27 in x and len(x)>1)
    raw[split] = frame
    source_meta[split] = {'file_name':path.name,'sha256':sha_file(path),'n':len(frame)}
all_raw = pd.concat(raw.values(), ignore_index=True)
if all_raw['id'].duplicated().any():
    raise ValueError('Có ID trùng giữa các split; dừng để đối chiếu nguồn.')
duplicates = duplicate_records(all_raw, 'text', 'exact') + duplicate_records(all_raw, 'text_normalized', 'nfc_whitespace')
dup_df = pd.DataFrame(duplicates, columns=['kind','sample_ids','splits','rows','cross_split','conflicting_labels'])
dup_df.to_csv(PUBLIC/'audit'/'duplicate_groups.csv', index=False)
pd.DataFrame(repeated, columns=['split','sample_id','csv_row','raw_labels']).to_csv(PUBLIC/'audit'/'repeated_label_ids.csv',index=False)
all_raw.loc[all_raw['neutral_with_other'], ['id','source_split','labels']].to_csv(PUBLIC/'audit'/'neutral_conflicts.csv',index=False)
audit = {'source_files':source_meta, 'total_samples':len(all_raw), 'n_labels':28,
         'neutral_conflicts':{s:int(f['neutral_with_other'].sum()) for s,f in raw.items()},
         'repeated_label_lists':repeated, 'duplicates':duplicates,
         'original_split_algorithm':'Không có bằng chứng xác nhận thuật toán phân tầng trong các file được cung cấp.',
         'audit_scope':'Kiểm tra ID, nội dung chính xác, NFC và khoảng trắng. Không bảo đảm phát hiện mọi diễn đạt gần nghĩa.'}
write_json(PUBLIC/'audit'/'audit_summary.json', audit)
print('Đã kiểm tra',len(all_raw),'mẫu; 28 nhãn. Neutral đi cùng nhãn khác:',sum(audit['neutral_conflicts'].values()))
display(dup_df)
display(pd.DataFrame(repeated))
print('Quy tắc bên dưới được áp dụng vào bản xử lý; các CSV nguồn không bị ghi đè.')

# %% 5 Chốt split và lưu toàn bộ quyết định xử lý
# Với nhóm văn bản trùng NFC/khoảng trắng: ưu tiên giữ test, rồi val, rồi train.
# Trong cùng split, giữ ID nhỏ nhất theo thứ tự chuỗi. Không dùng điểm mô hình để quyết định.
if dup_df['conflicting_labels'].any():
    raise ValueError('Có văn bản trùng nhưng nhãn khác nhau; cần quyết định riêng trước khi chạy.')
rank = {'test':0,'val':1,'train':2}
ordered = all_raw.assign(_rank=all_raw['source_split'].map(rank)).sort_values(['_rank','id'])
keep_ids = set(ordered.drop_duplicates('text_normalized',keep='first')['id'])
clean_all = all_raw.loc[all_raw['id'].isin(keep_ids)].copy()
excluded = all_raw.loc[~all_raw['id'].isin(keep_ids), ['id','source_split']].copy()
excluded['reason'] = 'duplicate_text_after_nfc_whitespace'
excluded.to_csv(PUBLIC/'protocol'/'excluded_ids.csv',index=False)

if SPLIT_MODE == 'provided_clean':
    data = {s:clean_all.loc[clean_all.source_split.eq(s)].copy().reset_index(drop=True) for s in raw}
    split_note = 'Giữ split được cung cấp sau loại trùng; không khẳng định thuật toán gốc đã phân tầng multi-label.'
elif SPLIT_MODE == 'restratify_all':
    # Lựa chọn thay thế, không được chọn sau khi xem kết quả test.
    if importlib.util.find_spec('iterstrat') is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q','iterative-stratification==0.1.9'])
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    pool = clean_all.sort_values('id').reset_index(drop=True)
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=SEED)
    train_idx, held_idx = next(splitter.split(np.zeros((len(pool),1)),multilabel_matrix(pool)))
    held = pool.iloc[held_idx].reset_index(drop=True)
    splitter2 = MultilabelStratifiedShuffleSplit(n_splits=1,test_size=0.5,random_state=SEED+1)
    val_idx, test_idx = next(splitter2.split(np.zeros((len(held),1)),multilabel_matrix(held)))
    data = {'train':pool.iloc[train_idx].copy(), 'val':held.iloc[val_idx].copy(), 'test':held.iloc[test_idx].copy()}
    data = {s:f.reset_index(drop=True) for s,f in data.items()}
    split_note = 'Chia lại toàn bộ bản loại trùng bằng iterative multi-label stratification 80/10/10; không phải split bài báo.'
else:
    raise ValueError('SPLIT_MODE không hợp lệ')
for a,b in combinations(data,2):
    assert not (set(data[a].id)&set(data[b].id))
    assert not (set(data[a].text_normalized)&set(data[b].text_normalized))
Y = {s:multilabel_matrix(f) for s,f in data.items()}
assert all((y.sum(axis=0)>0).all() for y in Y.values()), 'Có nhãn thiếu mẫu dương trong một split'
for s,f in data.items():
    f[['id']].rename(columns={'id':'sample_id'}).to_csv(PUBLIC/'protocol'/f'{s}_ids.csv',index=False)
    raw[s][['id']].to_csv(PUBLIC/'protocol'/f'{s}_source_ids.csv',index=False)
    export = f[['id','source_split','text_normalized','neutral_with_other']].copy()
    export['labels'] = f['label_ids'].map(json.dumps)
    export = export.rename(columns={'id':'sample_id','text_normalized':'text'})
    export.to_csv(PRIVATE/'prepared'/f'{s}.csv',index=False)
mapping = [{'id':i,'label':en,'meaning_vi':vi} for i,(en,vi) in enumerate(zip(LABELS,LABELS_VI))]
write_json(PUBLIC/'protocol'/'label_mapping.json',{'source':MAPPING_SOURCE,'verified_on':'2026-11-04','labels':mapping})
config = {'seed':SEED,'split_mode':SPLIT_MODE,'split_note':split_note,'output_dimension':28,
          'neutral_policy':'Giữ nhãn nguồn, kể cả neutral đi cùng cảm xúc khác; không ép độc quyền hoặc top-1.',
          'duplicate_policy':'NFC + collapse whitespace; keep test > val > train; then lexicographically smallest id',
          'label_policy':'Sorted unique integer IDs; repeated label contributes once',
          'text_policy':'Unicode NFC + collapse whitespace; preserve case, accents, emoji, punctuation and teencode',
          'tier_rule':{'head_min':1500,'mid_min':800,'tail':'<800'},
          'style_rules':{'short_max_whitespace_tokens':10,'emoji_heavy_min_count':2},
          'test_use':'Structural audit only; no model selection, threshold tuning or error-driven design on test',
          'counts':{s:len(f) for s,f in data.items()},'source_files':source_meta}
prepared_hashes = {s:sha_file(PRIVATE/'prepared'/f'{s}.csv') for s in data}
fingerprint = hashlib.sha256(json.dumps({'config':config,'prepared_hashes':prepared_hashes},sort_keys=True).encode()).hexdigest()
config['data_fingerprint'] = fingerprint
config['prepared_sha256'] = prepared_hashes
write_json(PUBLIC/'protocol'/'protocol.json',config)
print(split_note)
display(pd.DataFrame([{'split':s,'original_n':len(raw[s]),'used_n':len(f)} for s,f in data.items()]))
display(excluded)

# %% 6 Phân tích nhãn và label cardinality
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.dpi':130})
freq = Y['train'].sum(axis=0)
tiers = np.where(freq>=1500,'head',np.where(freq>=800,'mid','tail'))
label_table = pd.DataFrame(mapping)
label_table['train_count'] = freq
label_table['train_rate'] = freq/len(data['train'])
label_table['frequency_tier'] = tiers
for s in ['val','test']:
    label_table[s+'_count'] = Y[s].sum(axis=0)
    label_table[s+'_rate'] = Y[s].mean(axis=0)
label_table.to_csv(PUBLIC/'eda'/'label_distribution.csv',index=False)
write_json(PUBLIC/'protocol'/'frequency_tiers.json',{'rule':config['tier_rule'],'labels':LABELS,'tiers':tiers.tolist(),'train_counts':freq.tolist()})
summary = []
card_rows = []
for s,y in Y.items():
    cards = y.sum(axis=1)
    summary.append({'split':s,'n':len(y),'mean_cardinality':float(cards.mean()),
                    'multilabel_rate':float((cards>1).mean()),'cardinality_zero':int((cards==0).sum()),
                    'neutral_with_other':int(data[s]['neutral_with_other'].sum())})
    for c,n in sorted(Counter(cards.tolist()).items()):
        card_rows.append({'split':s,'cardinality':c,'count':n,'rate':n/len(y)})
pd.DataFrame(summary).to_csv(PUBLIC/'eda'/'split_summary.csv',index=False)
pd.DataFrame(card_rows).to_csv(PUBLIC/'eda'/'cardinality_distribution.csv',index=False)
def save_figure(name):
    plt.tight_layout()
    plt.savefig(PUBLIC/'eda'/name,bbox_inches='tight')
    plt.show()
    plt.close()
order = np.argsort(freq)
plt.figure(figsize=(10,8))
palette = {'head':'#236A91','mid':'#66A5AD','tail':'#D8A657'}
plt.barh(np.array(LABELS)[order],freq[order],color=[palette[t] for t in tiers[order]])
plt.xlabel('Số mẫu dương trong train');plt.title('Tần suất 28 nhãn sau kiểm tra dữ liệu')
save_figure('01_label_frequency.png')
card_df = pd.DataFrame(card_rows)
pivot = card_df.pivot(index='cardinality',columns='split',values='rate').fillna(0)
pivot[['train','val','test']].plot.bar(figsize=(8,4),rot=0)
plt.xlabel('Số nhãn dương mỗi bình luận');plt.ylabel('Tỷ lệ mẫu');plt.title('Phân phối label cardinality')
save_figure('02_cardinality.png')
display(pd.DataFrame(summary))

# %% 7 Đồng xuất hiện và tương quan chỉ trên train
train_y = Y['train'].astype(np.int64)  # Tránh tràn số uint8 khi nhân ma trận.
cooccurrence = train_y.T @ train_y
correlation = np.corrcoef(train_y,rowvar=False)
pd.DataFrame(cooccurrence,index=LABELS,columns=LABELS).to_csv(PUBLIC/'eda'/'train_cooccurrence.csv')
pd.DataFrame(correlation,index=LABELS,columns=LABELS).to_csv(PUBLIC/'eda'/'train_correlation.csv')
pairs = pd.DataFrame([{'label_a':LABELS[a],'label_b':LABELS[b],
                       'train_cooccurrence':int(cooccurrence[a,b]),'pearson_phi':float(correlation[a,b])}
                      for a,b in combinations(range(28),2)]).sort_values(['train_cooccurrence','label_a','label_b'],ascending=[False,True,True])
pairs.to_csv(PUBLIC/'eda'/'train_label_pairs.csv',index=False)
for matrix,name,title,vmin,vmax,cmap in [
    (cooccurrence,'03_cooccurrence.png','Số mẫu đồng xuất hiện hai nhãn trong train',0,None,'Blues'),
    (correlation,'04_correlation.png','Tương quan Pearson phi giữa nhãn trong train',-1,1,'RdBu_r')]:
    plt.figure(figsize=(12,10))
    plt.imshow(matrix,cmap=cmap,vmin=vmin,vmax=vmax);plt.colorbar(shrink=.75)
    plt.xticks(range(28),LABELS,rotation=90,fontsize=8);plt.yticks(range(28),LABELS,fontsize=8)
    plt.title(title);save_figure(name)
display(pairs.head(10))

# %% 8 Độ dài văn bản và đặc điểm ngôn ngữ mạng xã hội
# Các dấu hiệu dưới đây là heuristic được khai báo trước, không phải nhãn ngôn ngữ do chuyên gia xác nhận.
TEENCODE = {'ko','k','khum','hok','hông','j','z','v','dc','đc','mik','mn','bt','r','cx','ny','iu'}
SLANG = {'vãi','vl','vcl','đỉnh','hóng','xỉu','lụy','flex','haha','huhu'}
def text_features(text):
    tokens = re.findall(r'\w+',text.casefold(),flags=re.UNICODE)
    em_count = len(emoji.emoji_list(text))
    return {'characters':len(text),'whitespace_tokens':len(text.split()),'emoji_count':em_count,
            'has_emoji':em_count>0,'emoji_heavy':em_count>=2,'short':len(text.split())<=10,
            'teencode':bool(set(tokens)&TEENCODE),'slang':bool(set(tokens)&SLANG),
            'nonstandard_surface':bool(re.search(r'([!?.,])\1{1,}|([^\W\d_])\2{2,}',text,re.UNICODE))}
feature_frames = {}
length_rows = [];style_rows=[]
for s,f in data.items():
    features = pd.DataFrame([text_features(x) for x in f['text_normalized']])
    features.insert(0,'sample_id',f['id'].values)
    feature_frames[s]=features
    features.to_csv(PUBLIC/'eda'/f'{s}_text_features.csv',index=False)
    for col in ['characters','whitespace_tokens']:
        x=features[col]
        length_rows.append({'split':s,'measure':col,'mean':float(x.mean()),'median':float(x.median()),
                            'p90':float(x.quantile(.90)),'p95':float(x.quantile(.95)),
                            'p99':float(x.quantile(.99)),'max':int(x.max())})
    for col in ['has_emoji','emoji_heavy','short','teencode','slang','nonstandard_surface']:
        style_rows.append({'split':s,'feature':col,'count':int(features[col].sum()),'rate':float(features[col].mean())})
pd.DataFrame(length_rows).to_csv(PUBLIC/'eda'/'length_summary.csv',index=False)
pd.DataFrame(style_rows).to_csv(PUBLIC/'eda'/'style_summary.csv',index=False)
write_json(PUBLIC/'protocol'/'text_feature_rules.json',{'teencode_tokens':sorted(TEENCODE),'slang_tokens':sorted(SLANG),
           'short':'<=10 whitespace tokens','emoji_heavy':'>=2 emoji matches using emoji.emoji_list',
           'nonstandard_surface':'Repeated punctuation or a letter repeated >=3 times; not a complete syntax detector',
           'emoji_package_version':version('emoji')})
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,col,title in zip(axes,['characters','whitespace_tokens'],['Độ dài theo ký tự','Độ dài theo khoảng trắng']):
    x=feature_frames['train'][col]
    ax.hist(x,bins=50,color='#236A91');ax.set_yscale('log')
    ax.set_title(title);ax.set_xlabel(col);ax.set_ylabel('Số mẫu train log scale')
save_figure('05_text_lengths.png')
styles=pd.DataFrame(style_rows).query("split=='train'")
plt.figure(figsize=(9,4));plt.bar(styles.feature,styles.rate,color='#66A5AD')
plt.xticks(rotation=20,ha='right');plt.ylabel('Tỷ lệ mẫu train');plt.title('Dấu hiệu ngôn ngữ theo quy tắc cố định')
save_figure('06_text_styles.png')
qual=[]
for col in ['has_emoji','teencode','slang','nonstandard_surface']:
    candidates=feature_frames['train'].loc[feature_frames['train'][col],'sample_id'].tolist()
    chosen=data['train'].loc[data['train'].id.isin(candidates)].head(5)
    for r in chosen.to_dict('records'):
        qual.append({'feature':col,'sample_id':r['id'],'text':r['text_normalized'],'labels':json.dumps(r['label_ids'])})
pd.DataFrame(qual).to_csv(PRIVATE/'qualitative_samples_private.csv',index=False)
display(pd.DataFrame(length_rows))
display(styles)

# %% 9 Lưu bằng chứng môi trường và xác nhận đầu ra
env={'python':sys.version,'platform':platform.platform(),
     'packages':{p:version(p) for p in ['numpy','pandas','scikit-learn','scipy','matplotlib','emoji']}}
write_json(PUBLIC/'protocol'/'preprocess_environment.json',env)
write_json(PUBLIC/'protocol'/'preprocess_complete.json',{'status':'completed','data_fingerprint':fingerprint,
           'prepared_sha256':prepared_hashes,'normalization':'NFC and whitespace only','label_order':LABELS})
print('HOÀN THÀNH NOTEBOOK 1')
print('Bản dữ liệu xử lý riêng tư:',PRIVATE/'prepared')
print('Bằng chứng EDA và protocol:',PUBLIC)
print('Mở notebook 2; giữ nguyên PROJECT_DIR. Không cần sao chép biến giữa hai notebook.')
print('Lưu ý còn mở: phương pháp phân tầng split gốc chưa xác minh; neutral giữ theo nhãn nguồn.')
