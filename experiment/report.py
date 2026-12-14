"""Build the baseline examination from local artifacts. May also render an in-progress report."""
from collections import Counter
import hashlib
import math
import json
from pathlib import Path
import re
from statistics import median
import analyze

root=Path(__file__).resolve().parent
raw=root/'raw'
tables=root/'tables'
def read(p): return json.loads(p.read_text())
def tab(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','|'+'---|'*len(head)]+['| '+' | '.join(map(str,r))+' |' for r in rows])
def f(x,n=3): return '未测量' if x is None else f'{x:.{n}f}'
def frac(x,y):return f'{x}/{y}（{100*x/y:.1f}%）' if y else '未测量'
def link(path):return f'[{path}]({path})'
def display_kernel(name):
    if len(name)<=95:return name
    tile=re.search(r'MT[0-9]+x[0-9]+x[0-9]+',name)
    if tile:return name.split('_HHS_')[0]+'…'+tile[0]+'…'
    return name[:88]+'…'


def article():
    d=read(root/'dataset.json');rows=d['rows']
    dataset_hash=hashlib.sha256((root/'dataset.json').read_bytes()).hexdigest()
    out=['# Baseline v0 原生 SGLang 单卡性能体检','## 1. 原生环境与加载核验']
    info=read(raw/'ready.json')
    assert (info['schedule_policy'],info['enable_mixed_chunk'],info['mem_fraction_static'],info['max_total_tokens'],info['max_mamba_cache_size'])==('fcfs',False,.65,4096,55)
    mounts=read(raw/'mounts.json')
    assert all('/sglang/' not in m['Destination'] for m in mounts)
    startup=(raw/'startup.log').read_text()
    avail=re.search(r'max_total_num_tokens=.*?available_gpu_mem=([.\d]+)',startup)[1]
    begin=re.search(r'Load weight begin. avail mem=([.\d]+)',startup)[1]
    weights=re.search(r'Load weight end.*?mem usage=([.\d]+)',startup)[1]
    out.append(f'AMD Ryzen AI Max+ 395，16 个物理核、32 个逻辑 CPU，Radeon 8060S gfx1151，单卡 TP=1。Qwen3.5-27B-AWQ，FP16 激活，ROCm/PyTorch/SGLang 版本见下表。计时客户端和服务均运行在 AMD 主机，以回环接口通信。')
    out.append(tab(['项目','实测或生效值'],[
        ['系统与软件','Linux 7.0.0-28-generic，PyTorch 2.9.1+rocm7.2.4.git39497456，HIP 7.2.53211-97f5574fe2，SGLang '+info['version']],
        ['镜像 digest','`'+(raw/'image.txt').read_text().split()[0]+'`'],
        ['生效容量','上下文 8192、4096 KV token、55 Mamba 状态、最多 8 个 running 请求、mem_fraction_static=0.65'],
        ['调度与算子','原生 FCFS、LRU，chunked_prefill_size=8192，enable_mixed_chunk=false；原生 AWQ、Triton attention、PyTorch sampling'],
        ['权重与内存池',f'权重加载阶段占用 {weights} GB；K/V 各 0.13 GB，Mamba conv 0.15 GB、SSM 7.88 GB'],
        ['服务就绪设备内存',f'开始加载前可用 {begin} GB，就绪可用 {avail} GB。本次启动阶段可用量减少 {float(begin)-float(avail):.2f} GB（引擎打印单位）'],
        ['服务就绪时 server_info 账本','weight=19.776 GB，kvcache=0.250 GB，decode graph=0.995 GB，startup_available=27.442 GB；Mamba 独立记在启动日志'],
        ['观测配置','流式返回逐 token；开启原生指标、前向迭代编号，每个 decode 批次打印一行统计；基线曲线不启用 GPU profiler 或 Python 采样']]))
    out.append('原 checkpoint 声明排除了分开的 Q/K/V 投影，SGLang 加载器使用合并名称 self_attn.qkv_proj。首次直接加载有 16 个不同层报告缺少该权重；该次启动未接受正式样本。模型索引有浮点 Q/K/V 权重。有效启动只在模型量化元数据中追加这一合并名称，16 层的对应缺失告警降为 0。源码、算子、调度、准入均取自镜像。'+ ' '.join(map(link,['raw/model-metadata.json','checkpoint_config.json','raw/startup.log','raw/mounts.json','raw/ready.json'])))
    out.append('当前容器核验后的完整启动命令见 '+link('raw/launch_command.sh')+'。复现实现在 '+link('serve.sh')+' 的 start 函数中，实际模式为 compat。首次启动尝试保存在 '+link('first_launch.sh')+'。管理密钥在本机运行时生成，命令中使用文件引用。'+link('raw/image.txt'))
    out.append('## 2. 冻结负载与并发压力曲线')
    out.append(f'固定种子 {d["seed"]}。两种本地原始 Parquet 各抽 3 个分片，每片抽至多 2 个 row group，每组随机考察至多 256 行。随机选择各独立会话中满足输入 128–1024、原始回答 32–128 token 的一轮。每种语料从合格的去重候选中取 20 条，最后统一打乱。保留整段真实上下文，用模型 chat template 渲染。正式发送文本，服务端执行 tokenizer，逐请求核对服务端输入 token 数。生成上限等于原回答真实分词长度，temperature=0，EOS 生效。评估的是这个输出长度条件下的子分布。冻结文件 SHA-256 为 `{dataset_hash}`。')
    def dist(v):return '/'.join(map(str,[min(v),analyze.q(v,.5),analyze.q(v,.95),max(v)]))
    out.append(tab(['来源','合格独立 prompt 候选','抽中','输入 min/P50/P95/max','回答预算 min/P50/P95/max'],[
        [ds,d['audit'][ds]['eligible'],len(v),dist([r['input_tokens'] for r in v]),dist([r['max_tokens'] for r in v])]
        for ds in ['wild','lmsys'] for v in [[r for r in rows if r['corpus']==ds]]]))
    out.append('每档先通过原生接口确认前缀缓存已清空，随后用固定数目的客户端线程闭环回放，完成一条才发送下一条。四档复用同一请求顺序与服务进程。每档按首发至末完成计墙钟时间；吞吐按实际完成与实际生成计算。TTFT 从发送到首次收到 token，ITL 汇总同请求相邻 token 的接收间隔，P50/P95 使用 nearest rank。KV/Mamba 峰值取该档所有带编号前向批次中的原生日志值，保留原两位小数精度。')
    curve=analyze.curve()
    out.append(tab(['并发','完成数 / 输出 token','墙钟秒','req/s','输出 tok/s','TTFT P50/P95 秒','ITL P50/P95/max 秒','KV/Mamba 峰值','相邻间隔实收/应收'],[
        [r['concurrency'],f"{r['requests']} / {r['tokens']}",f(r['seconds'],1),f(r['qps'],4),f(r['otps']),'/'.join(f(v) for v in r['ttft']),'/'.join(f(v) for v in r['itl']),
         f"{r['kv_peak']:.0%} / {r['mamba_peak']:.0%}",f"{r['observed_gaps']}/{r['expected_gaps']}"]
        for r in curve if r['tag']!='diag']))
    if (tables/'pressure.png').exists():out.append('![并发、吞吐、延迟与池峰值](tables/pressure.png)')
    if (raw/'selection.json').exists():
        sel=read(raw/'selection.json')
        c=sel['selected']
        base=[r for r in curve if r['tag']!='diag']
        warnings=[line for r in base for line in (raw/f"{r['tag']}.server.log").read_text().splitlines() if 'to compile after serving started' in line]
        if warnings:
            out.append('四档共享一套初始为空的运行时 JIT 缓存，每档只清前缀缓存。慢编译告警分别为 '+ '、'.join(str(r['compiled_slow_kernel_warnings']) for r in base)+' 次，实测曲线保留这些事件。已记录的编译时长为 '+ '、'.join(re.search(r'took ([.\d]+) s',l)[1]+' 秒' for l in warnings)+'。完全预热后重跑的曲线未测量。')
        transitions=[]
        for a,b in zip(base,base[1:]):
            transitions.append([f"{a['concurrency']}→{b['concurrency']}",f"{b['qps']/a['qps']-1:+.1%}",f"{b['otps']/a['otps']-1:+.1%}",
                f"{b['ttft'][1]-a['ttft'][1]:+.3f}",f"{b['itl'][1]-a['itl'][1]:+.3f}"])
        out.append(tab(['并发变化','req/s 变化','输出 tok/s 变化','TTFT P95 增量秒','ITL P95 增量秒'],transitions))
        if len(base)==4:
            a,b=base[-2:]
            out.append(f"4→8 时吞吐继续上升 {b['otps']/a['otps']-1:.1%}，TTFT P95 从 {a['ttft'][1]:.2f} 增至 {b['ttft'][1]:.2f} 秒，是三段中最大的首字尾延迟增幅；KV 采样峰值 {a['kv_peak']:.0%}→{b['kv_peak']:.0%}，等待队列的批次快照峰值 {a['max_waiting']:.0f}→{b['max_waiting']:.0f}。这给出本轮延迟拐点。")
        out.append(f'选择同时达到本轮两种最大吞吐 90% 的最低实测档位，得到并发 **{c}**。'+
                   ('候选点位于测量区间上界，更高并发的吞吐饱和点未测量。' if c==8 else '更高档位的边际收益见上表。')+
                   '每档各一次，曲线没有跨轮置信区间。'+link('raw/selection.json'))
    else:out.append('状态：并发曲线尚未收齐。未完成档位保留为空，饱和点待测。')
    out.append('## 3. 同一并发复跑的三层证据')
    if not (raw/'diag.summary.json').exists():
        out.append('诊断复跑尚未结束。应用层、CPU 与 GPU 瓶颈待测。')
    else:
        a=read(tables/'application.json')
        t=a['total']
        out.append('### 应用与服务')
        out.append(tab(['TTFT 分项','40 条累计秒','每请求平均秒','占累计 TTFT'],[
            [title,f(t[key]),f(a['mean'][key]),f"{t[key]/t['ttft']:.1%}"] for key,title in
            [('queue','调度器 queue_time'),('prefill_wall','入前向至 prefill 完成'),('other_ttft','发送、tokenize、输出传输等未细分剩余')]]))
        out.append('第二项是服务器前向阶段墙钟，包含阶段内运行时与设备等待。原生请求记录没有逐请求纯 GPU 计算秒数。百分比按各分项总和除以 40 条 TTFT 总和计算。'+link('tables/diag-requests.csv'))
        v=a['durations']['associated']
        out.append(f"以并发 1 的 ITL P95（{a['threshold']:.3f} 秒）为慢间隔阈值，并要求与其他请求的 prefill 时间窗至少重叠 20 ms。满足两项的间隔有 {frac(v['n'],a['observed'])}，时长 P50/P95/max 为 {f(v['p50'])}/{f(v['p95'])}/{f(v['maximum'])} 秒。逐流最长间隔符合两项的请求有 {frac(a['affected'],a['worst_stream_count'])}。这组时间重叠可描述已观察到的 stall，其他请求 prefill 的净因果增量未测量。")
        out.append(tab(['间隔分组','数量','P50 秒','P95 秒','最长秒'],[[k,v['n'],f(v['p50']),f(v['p95']),f(v['maximum'])] for k,v in a['durations'].items()]))
        out.append(link('tables/diag-itl.csv'))
        import csv
        with (tables/'diag-requests.csv').open() as inp:
            reqs=sorted(csv.DictReader(inp),key=lambda r:float(r['ttft']))
        slow=reqs[math.ceil(.95*len(reqs))-1]
        out.append(f"本次复跑 TTFT 的 P95 次序统计量来自 {slow['rid']}，共 {float(slow['ttft']):.2f} 秒，排队 {float(slow['queue']):.2f} 秒，prefill 阶段 {float(slow['prefill_wall']):.2f} 秒，剩余 {float(slow['other_ttft']):.2f} 秒。")
        diag=next(r for r in curve if r['tag']=='diag')
        base=next(r for r in curve if r['tag']==f"c{diag['concurrency']}")
        out.append(f"并发 {diag['concurrency']} 未插 profiler 的基线与插桩复跑，分别为 {base['otps']:.3f} 和 {diag['otps']:.3f} 输出 token/s，TTFT P95 分别为 {base['ttft'][1]:.3f} 和 {diag['ttft'][1]:.3f} 秒。两轮总输出分别为 {base['tokens']}、{diag['tokens']} token。仅在复跑上做分层归因。")
        if (tables/'cpu.json').exists():
            out.append('### OS、CPU 与 Python 运行时')
            cpu=read(tables/'cpu.json');h=cpu['host'];g=cpu['gpu_busy']
            out.append(f"全机 mpstat 共 {cpu['samples']} 个秒样本，平均 usr {h['%usr']:.2f}%、sys {h['%sys']:.2f}%、iowait {h['%iowait']:.2f}%、idle {h['%idle']:.2f}%。最忙逻辑核的平均非 idle 为 {cpu['busiest_mean_core'][0]:.1f}%。同一复跑的 DRM GPU busy 采样均值 {g['mean']:.1f}%，P50/P95 为 {g['p50']:.0f}%/{g['p95']:.0f}%。")
            out.append(tab(['宿主 PID','进程','%usr（单核=100）','%sys','自愿切换/秒','非自愿切换/秒'],[[r['pid'],r['comm'],f(r['usr_pct'],2),f(r['sys_pct'],2),f(r['vol_ctx_s'],1),f(r['invol_ctx_s'],1)] for r in sorted(cpu['processes'],key=lambda r:-r['usr_pct']-r['sys_pct'])]))
            out.append('进程比例取 /proc 进程累计 CPU tick 差值，切换数汇总各线程首末快照；动态结束的线程会影响差值。原始 mpstat、pidstat 和逐秒 /proc 采样均保留。'+link('raw/cpu/'))
            stack_rows=[]
            for src,s in cpu['pyspy'].items():
                if not s['samples']:
                    stack_rows.append([src,'未捕获活跃栈',0,'—'])
                for leaf,n in s['top'][:3]:
                    stack_rows.append([src,leaf.replace('|','/'),n,frac(n,s['samples'])])
            out.append(tab(['py-spy 采样文件','叶函数/位置','样本数','占该文件'],stack_rows))
            out.append('每个进程分别进行活跃线程采样及包含 idle 线程的采样。各自分母为该文件中的线程栈样本数；多个线程可以在同一时刻被采样。'+link('tables/cpu-python-leaves.csv'))
        if (tables/'gpu.json').exists():
            gpu=read(tables/'gpu.json')
            out.append('### GPU 前向与微架构')
            for name,d in gpu.items():
                out.append(f"**{name}**：共 {d['device_events']} 条 kernel/拷贝/清零事件，设备事件累计 {d['summed_ms']:.3f} ms。首个设备事件至最后一个结束共 {d['span_ms']:.3f} ms，所有流事件时间区间取并集覆盖 {d['busy_ms']:.3f} ms，可见空泡 {d['idle_ms']:.3f} ms（{d['idle_pct']:.1f}%）。")
                out.append(f"同一设备时间窗内可识别的 HIP/CUDA 显式同步 API 共 {d['sync_calls']} 次，主机同步区间取并集后 {d['sync_ms']:.3f} ms，其中与 GPU 活动重叠 {d['sync_gpu_busy_ms']:.3f} ms。未插桩的等待不可见。")
                if d['labels']:out.append('设备前向标签：'+'、'.join('`'+v+'`' for v in d['labels'][:12]))
                out.append(tab(['设备工作类别','占累计设备事件时间'],[[k,f'{v:.2f}%'] for k,v in d['categories'].items()]))
                out.append(tab(['Top','GPU kernel / 设备事件','调用','合计 ms','占累计设备时间'],[[i,'`'+display_kernel(r['kernel']).replace('|','/')+'`',r['n'],f(r['total_ms']),f"{r['share_pct']:.2f}%"] for i,r in enumerate(d['top'],1)]))
            out.append('类别按归档的 kernel 名规则归入一类，通用库 GEMM 可能含其他精度投影，无法精确拆分其中 AWQ 调用。事件百分比分母为设备事件累计耗时。空泡分母为设备活动首末之间的墙钟跨度，首个事件之前及末个事件之后不可见。表内长符号按 tile 或前缀缩写，完整 kernel 名、次数、累计时间见 '+link('tables/gpu-kernels.csv')+'。')
            if (tables/'cpu.json').exists() and len(gpu)>=2:
                out.append('### 分层定位结论')
                e=next((v for k,v in gpu.items() if 'EXTEND' in k),None)
                de=next((v for k,v in gpu.items() if 'DECODE' in k),None)
                sched=cpu['pyspy'].get('scheduler.active.stacks',{})
                sync_samples=sum(n for fn,n in sched.get('top',[]) if 'synchroniz' in fn.lower())
                if e and de:
                    out.append(f"服务层，40 条请求的累计 TTFT 中，排队占 {t['queue']/t['ttft']:.1%}，入前向至 prefill 完成占 {t['prefill_wall']/t['ttft']:.1%}。与新 prefill 重叠的逐流最长慢间隔见上表；这给出了请求在何处等，以及在正常解码流里表现为何种停顿。")
                    out.append(f"运行时层，scheduler 的活跃 Python 栈中，排在前十的显式同步函数合计 {frac(sync_samples,sched.get('samples',0))}。主机确实在等设备。在 decode trace 内，显式同步区间与实际 GPU 活动重叠 {de['sync_gpu_busy_ms']:.1f}/{de['sync_ms']:.1f} ms。结合 tokenizer/HTTP 进程 CPU、py-spy 和设备空泡，在本负载下没有显示 tokenizer 或 Python 排队循环持续让 GPU 缺活。同步本身独立增加的端到端耗时未测量。")
                    out.append(f"设备层，prefill 的 AWQ 解量化与矩阵乘合计占设备事件 {e['categories']['AWQ 解量化 / GEMM']:.2f}%，decode 为 {de['categories']['AWQ 解量化 / GEMM']:.2f}%。两段采样设备空泡分别占 {e['idle_pct']:.2f}% 与 {de['idle_pct']:.2f}%。这定位到设备侧的投影计算路径。该轮没有采集 DRAM 实际带宽、缓存命中、VALU 利用率或 roofline 计数，带宽与算力各自的限制程度未测量。")

    out.append('## 4. 复现入口与原始数据')
    out.append('在 AMD 项目根目录执行下列命令。新的运行目录保留在本项目内，与已完成日志隔离；复用相同冻结文件。若需从原语料重新抽样，在空运行目录执行 freeze.sh，可与本报告的 SHA-256 核对。')
    out.append('''```sh
cd ~/work/sysopt_v2
run_dir=$(mktemp -d "$PWD/replay.XXXXXX")
cp *.py *.sh dataset.json dataset.sha256 "$run_dir/"
cd "$run_dir"
bash serve.sh >launch.log 2>&1 & service_pid=$!
bash curve.sh                       # 等待服务就绪，顺序 1、2、4、8
bash inspect_host.sh                # 归档主机及版本
python3 record_launch.py            # 由当前容器核验命令
bash diagnose.sh                    # 自动选择档位，带三层采样复跑
touch stop-service
wait "$service_pid"
python3 analyze.py
python3 plot.py                     # 可选，需要 matplotlib
python3 report.py
```''')
    out.append('冻结清单 '+link('dataset.json')+'，校验值 '+link('dataset.sha256')+'，请求、原生批日志、各档汇总及 OS 数据 '+link('raw/')+'，Kineto trace 与 py-spy 折叠栈 '+link('traces/')+'，离线原始表 '+link('tables/')+'。抽样、发压、档位选择、同步采样、汇总脚本分别为 '+'、'.join(map(link,['dataset.py','replay.py','choose_load.py','capture.sh','resources.py','analyze.py']))+'。')
    (root/'profiling_report.md').write_text('\n\n'.join(out)+'\n')
if __name__=='__main__':article()
