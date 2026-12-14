"""Throughput and latency across identical c=8 workloads, first round."""
import json
from pathlib import Path
import os
from metrics import ROOT

def plot(out):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'.mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matrix=json.loads((out/'matrix.json').read_text())
    arms=['v0','fixedmix','v1_sched','v2_full']
    fig,axs=plt.subplots(2,4,figsize=(15,6.4),layout='constrained')
    colors=['#5e6b74','#8063a1','#477e9c','#007867']
    for row,split in enumerate(['main','heldout']):
        data={r['arm']:r for r in matrix if r['round']==1 and r['split']==split}
        for col,(k,label) in enumerate([('tok_s','Output tokens/s'),('ttft95','TTFT P95 (s)'),('itl95','ITL P95 (s)'),('itl_max','Maximum ITL (s)')]):
            ax=axs[row][col];v=[data[arm][k] for arm in arms]
            bars=ax.bar(range(4),v,color=colors,width=.68)
            ax.set_xticks(range(4),['v0','fixedmix','v1 sched','v2 full'],rotation=15)
            ax.set_title(('Main' if row==0 else 'Held-out')+'  |  '+label);ax.set_ylim(0,max(v)*1.22)
            ax.bar_label(bars,labels=[f'{y:.2f}' for y in v],padding=3,fontsize=9)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Qwen3.5-27B-AWQ on Radeon 8060S  |  40 requests per workload, concurrency 8')
    fig.savefig(out/'optimization.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':plot(ROOT/'phase34_tables')
