"""Generate report figures from saved experiment tables, no inference."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main(root,out):
    rq=out/'rq1'/'tables';ext=out/'rq3_cpu'/'tables';figdir=out/'figures';figdir.mkdir(exist_ok=True)
    def finish(fig,name):
        fig.tight_layout();fig.savefig(figdir/name,dpi=170,bbox_inches='tight');plt.close(fig)
    labels=pd.read_csv(root/'outputs'/'eda'/'label_distribution.csv').sort_values('train_count')
    fig,ax=plt.subplots(figsize=(7,5));ax.barh(labels.label,labels.train_count,color=[{'head':'.15','mid':'.45','tail':'.73'}[t] for t in labels.frequency_tier])
    ax.tick_params(axis='y',labelsize=7);ax.set_xlabel('Positive examples in the cleaned training split')
    finish(fig,'frequency.png')
    d=pd.read_csv(rq/'overall.csv');fig,ax=plt.subplots(figsize=(6.8,2.8))
    test=d.query("split=='test'").set_index('strategy')
    ix=np.arange(3);ticks=['Fixed','Global','Per label']
    for offset,key,c in [(-.19,'macro_f1','.25'),(.19,'micro_f1','.7')]:
        ax.bar(ix+offset,test[key]*100,width=.34,color=c,label=key.replace('_',' ').title())
    ax.set_xticks(ix,ticks);ax.set_ylim(0,65);ax.set_ylabel('Test F1 (%)');ax.legend(frameon=False,ncol=2)
    finish(fig,'rq1_test_f1.png')
    df=pd.read_csv(rq/'per_label.csv').query("split=='test'").pivot(index='label',columns='strategy',values='f1')
    delta=(df.per_label-df.fixed).sort_values()*100
    fig,ax=plt.subplots(figsize=(7,4.8));ax.barh(delta.index,delta,color=['.3' if x>=0 else '.7' for x in delta])
    ax.tick_params(axis='y',labelsize=7);ax.axvline(0,color='black',linewidth=.6);ax.set_xlabel('Test F1 change: per-label minus fixed (percentage points)')
    finish(fig,'per_label_gain.png')
    df=pd.read_csv(ext/'frequency_tiers.csv').query("split=='test' and strategy=='fixed'").pivot(index='tier',columns='condition',values='macro_f1').loc[['head','mid','tail']]
    fig,ax=plt.subplots(figsize=(6.7,2.9));(df*100).rename(columns={'bce':'BCE','class_balanced':'Class-balanced BCE'}).plot.bar(ax=ax,color=['.25','.7'],rot=0)
    ax.set_xlabel('Training frequency tier');ax.set_ylabel('Test Macro-F1 (%)');ax.set_ylim(0,70);ax.legend(frameon=False,ncol=2)
    finish(fig,'rq3_tiers.png')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
