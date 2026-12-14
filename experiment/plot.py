"""Plot the four measured baseline points. Requires matplotlib."""
from pathlib import Path
import json
import os
p=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(p/'cache-check/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=[x for x in json.loads((p/'tables/curve.json').read_text()) if x['tag']!='diag']
assert len(r)==4
c=[x['concurrency'] for x in r]
fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
def plot(ax,y,label,col):
    ax.plot(c,y,marker='o',linewidth=2,color=col,label=label)
for ax in axes.flat:
    ax.set_xticks(c);ax.set_xlabel('Concurrent requests');ax.grid(alpha=.2)
plot(axes[0,0],[x['otps'] for x in r],'Output tok/s','#206b60')
axes[0,0].set(ylabel='Output tokens/s',title='Throughput')
t=axes[0,0].twinx()
plot(t,[x['qps'] for x in r],'Requests/s','#b96527')
t.set_ylabel('Requests/s',color='#b96527')
for ax,arr,head in [(axes[0,1],'ttft','Time to first token'),(axes[1,0],'itl','Inter-token latency')]:
    plot(ax,[x[arr][0] for x in r],'P50','#206b60');plot(ax,[x[arr][1] for x in r],'P95','#b96527')
    if arr=='itl':plot(ax,[x[arr][2] for x in r],'Max','#78529c')
    ax.set(ylabel='Seconds',title=head);ax.legend()
ax=axes[1,1]
plot(ax,[100*x['kv_peak'] for x in r],'KV','#206b60')
plot(ax,[100*x['mamba_peak'] for x in r],'Mamba','#b96527')
ax.set(ylabel='Peak pool use (%)',ylim=(0,103),title='Native pool accounting');ax.legend()
fig.suptitle('Baseline v0  |  40 fixed requests per point',fontsize=14)
fig.savefig(p/'tables/pressure.png',dpi=160)
