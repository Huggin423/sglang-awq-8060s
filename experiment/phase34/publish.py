"""Render the final research report from verified measurements and comparison traces."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean
from metrics import ROOT,compute,write_csv,jsonl
from profile_stats import run as profile_summary


def read(p):return json.loads(p.read_text())
def csvrows(p):return list(csv.DictReader(p.open()))
def table(h,rows):
    return '\n'.join(['| '+' | '.join(h)+' |','|'+'---|'*len(h)]+['| '+' | '.join(map(str,r))+' |' for r in rows])
def fmt(x,n=2):return f'{x:.{n}f}'
def triple(r,names):return ' / '.join(fmt(r[k],3) for k in names)
def pct(x,y):return f'{100*(x/y-1):+.1f}%'


def publish():
    p=ROOT/'phase34_tables';runs=ROOT/'phase34_runs'
    matrix=compute([runs,ROOT/'phase34_repeats'],p)
    prof=profile_summary(runs,p)
    D={(r['round'],r['split'],r['arm']):r for r in matrix}
    def main(a):return D[1,'main',a]
    def held(a,n=1):return D[n,'heldout',a]
    for a in ['v0','v1_sched','fixedmix','kernel_only','v2_full']: assert main(a)['n']==40
    for a in ['v0','fixedmix','v2_full']: assert held(a,2)['n']==40
    from figures import plot
    plot(p)
    micro=ROOT/'phase34/overlay'
    dispatch=read(micro/'dispatch.json')
    points=[json.loads(l) for l in (micro/'micro.log').read_text().splitlines() if l.startswith('{"name":')]
    assert len(points)==92
    raw=[]
    for pt in points:
        route=next(r for r in dispatch if r['name']==pt['name'] and r['low']<=pt['m']<=r['high'])
        opt=route['chosen'];mn=pt['median_ms']
        raw.append(dict(projection=pt['name'],m=pt['m'],k=pt['k'],n=pt['n'],chosen=opt,native_ms=mn['native'],chosen_ms=mn[opt],speedup=mn['native']/mn[opt],**pt['checks'][opt]))
    write_csv(p/'microbench.csv',raw)
    op_rows=[]
    for m in range(1,9):
        op_rows.append([m,*[fmt(next(x for x in raw if x['projection']==n and x['m']==m)['speedup'])+'×' for n in ['down','out','gateup','qkvz']]])
    baseline=main('v0');sched=main('v1_sched');full=main('v2_full');fixed=main('fixedmix');ko=main('kernel_only')
    payloads=[read(ROOT/f)['rows'] for f in ('dataset.json','heldout_dataset.json')]
    assert not ({r['session_sha256'] for r in payloads[0]} & {r['session_sha256'] for r in payloads[1]})
    assert not ({r['input_ids_sha256'] for r in payloads[0]} & {r['input_ids_sha256'] for r in payloads[1]})
    def ref(a,src,mode,bs,rows):
        return next(r for r in prof if (r['arm'],r['source'],r['mode'],r['bs'],r['rows'])==(a,src,mode,bs,rows))
    lengths=[233,max(r['input_tokens'] for r in payloads[0])]
    pairs=[('并发回放 decode，BS=8',ref('v0','pressure','DECODE',8,8),ref('v2_full','pressure','DECODE',8,8))]
    for m in lengths:
        pairs.append((f'相同冷输入 prefill，M={m}',ref('v0','matched','EXTEND',1,m),ref('v2_full','matched','EXTEND',1,m)))
    curve=read(ROOT/'tables/curve.json');app=read(ROOT/'tables/application.json');cpu=read(ROOT/'tables/cpu.json')
    primary={r['concurrency']:r for r in curve if r['tag']!='diag'}
    memory=read(ROOT/'raw/ready.json')['internal_states'][0]['memory_usage']
    states=re.search(r'conv_state size: ([.\d]+)GB, ssm_state size: ([.\d]+)GB',(ROOT/'raw/startup.log').read_text())
    mamba_gb=sum(float(x) for x in states.groups())

    original_gpu=read(ROOT/'tables/gpu.json')
    prefill_gpu=next(r for k,r in original_gpu.items() if 'EXTEND' in k)
    decode_gpu=next(r for k,r in original_gpu.items() if 'DECODE' in k)
    dq_share=next(r['share_pct'] for r in decode_gpu['top'] if r['kernel']=='awq_dequantize_kernel')
    pauses=app['durations']['associated'];tot=app['total']
    sched_stacks=cpu['pyspy']['scheduler.active.stacks']
    sync=sum(n for k,n in sched_stacks['top'] if 'synchroniz' in k.lower())
    text=['# 多轮对话推理中，预填充调度与 AWQ 投影如何影响生成延迟',
          '## 摘要',
          f"在一台 Ryzen AI Max+ 395 / Radeon 8060S 上，用两组互斥的真实对话比较原生服务、原生固定混批、活跃解码时的总行数上限，以及 AWQ 融合投影。并发 8 的主集上，完整方案相对本轮原生基线的输出吞吐为 **{full['tok_s']/baseline['tok_s']:.2f}×**，ITL P95 为 **{baseline['itl95']:.3f}→{full['itl95']:.3f} 秒**，整串贪心输出相同 **{full['exact']}/40**。两轮留出验证与强基线比较见第六节。",
          '## 一、研究意义与问题',
          '单卡同时服务多个用户时，新的长输入会与已经逐字输出的回答争用设备。用户同时感知首字等待与输出中的停顿。Qwen3.5-27B-AWQ 还需把压缩的 4-bit 权重用于 FP16 激活上的矩阵乘。本案例先测原生端到端服务，再从服务队列、CPU 等待与 GPU 时间定位延迟，在同一请求集上分离调度变化与算子变化。',
          '## 二、实验环境与负载',
          f"AMD Ryzen AI Max+ 395，16 物理核 / 32 线程，集成 Radeon 8060S（gfx1151）。Ubuntu 24.04.4、Linux 7.0.0-28-generic、ROCm 7.2.4、PyTorch 2.9.1+rocm7.2.4.git39497456、SGLang 0.5.24.dev1527+ge4c3f001d。TP=1、FP16 激活、4-bit AWQ group=128、Triton attention、原生 PyTorch sampling、LRU、FCFS。上下文参数 8192、KV 池 4096、Mamba 槽 55、最多 8 个 running、静态内存比例 0.65。原生诊断启动的权重占 {memory['weight']:.3f} GB、KV 占 {memory['kvcache']:.3f} GB、Mamba 约 {mamba_gb:.2f} GB，就绪时可用 {memory['startup_available']:.3f} GB。[环境清单](environment.md)",
          '原 checkpoint 的量化例外表列出了分立 Q、K、V，模型索引存放浮点权重；镜像加载器使用合并名称。首次未修正启动有 16 层报告 qkv_proj.weight 未载入。全部受测配置均在模型元数据的 modules_to_not_convert 中补上 self_attn.qkv_proj，相应的 16 层告警归零。量化位宽、真实模型权重文件与推理软件版本各组相同。[核验](raw/model-metadata.json)',
          table(['窗口','WildChat/LMSYS','输入 min–max','原始回答预算 min–max','预算合计','种子'],[[s,f"{sum(r['corpus']=='wild' for r in rows)}/{sum(r['corpus']=='lmsys' for r in rows)}",f"{min(r['input_tokens'] for r in rows)}–{max(r['input_tokens'] for r in rows)}",f"{min(r['max_tokens'] for r in rows)}–{max(r['max_tokens'] for r in rows)}",sum(r['max_tokens'] for r in rows),seed] for s,rows,seed in zip(['主集','留出'],payloads,[261206,261207])]),
          '保留真实多轮上下文，按模型模板发文本，以该轮语料中真实回答的分词长度设生成上限。温度 0，允许 EOS。窗口内随机固定顺序、闭环并发 8、每轮前清空前缀缓存；不跨窗口预置历史。两份清单的输入哈希和来源会话哈希交集均为 0。筛选条件使结果适用于此长度范围。相同重放顺序不能保证相同批组成。',
          '## 三、自顶向下测量与瓶颈定位',
          table(['原生并发','输出 tok/s','TTFT P95 秒','ITL P95 / Max 秒','KV / Mamba 峰值'],[[r['concurrency'],fmt(r['otps']),fmt(r['ttft'][1]),f"{r['itl'][1]:.3f} / {r['itl'][2]:.3f}",f"{r['kv_peak']:.0%} / {r['mamba_peak']:.0%}"] for r in curve if r['tag']!='diag']),
          f"并发 4→8 的输出吞吐变化 {pct(primary[8]['otps'],primary[4]['otps'])}，首字 P95 为 {primary[4]['ttft'][1]:.2f}→{primary[8]['ttft'][1]:.2f} 秒。原生诊断复跑中，排队占累计 TTFT 的 {tot['queue']/tot['ttft']:.1%}，进入前向至 prefill 完成占 {tot['prefill_wall']/tot['ttft']:.1%}。在 {app['observed']} 个字间隔中，有 {pauses['n']} 个长于并发 1 的 ITL P95（{app['threshold']:.3f} 秒），且与其他请求的 prefill 至少重叠 20 ms。这些间隔的 P95 为 {pauses['p95']:.2f} 秒、最长 {pauses['maximum']:.2f} 秒。时间重叠的净因果增量没有单独测量。",
          f"全机 CPU 平均 usr {cpu['host']['%usr']:.2f}%、sys {cpu['host']['%sys']:.2f}%，scheduler 的 {sched_stacks['samples']} 个活跃 Python 栈样本中 {sync} 个落在前十中的显式同步函数。原生 decode trace 中，独立 AWQ 解量化占设备事件 {dq_share:.2f}%；原生 prefill 采样的设备事件时间中，矩阵乘和 AWQ 解量化合计占 {prefill_gpu['categories']['AWQ 解量化 / GEMM']:.2f}%。占比取决于实际批形状，不能给出任意行数的整网速度。[原始体检报告](profiling_report.md)",
          '## 四、两层优化方法与可验证边界',
          '**调度层 v1_sched。** 空闲时允许最多 8192 行预填充预算，实际仍受 4096 KV 池等约束。有活跃 decode 时把传给 PrefillAdder 的总预算钳至 256。原生 PrefillAdder 自行扣除 decode_bs，因此有效新输入预算为 256−decode_bs。例：8 条 decode 共 8 行，prefill 最多 248 行。256 是本机矩阵 tile 和既有算子适用范围所启发的边界；本实验没有证明它在其他模型或硬件上最优。记录每个 EXTEND/MIXED 的实际行数，并在混合批超过 256 时立即报错。[补丁](phase34/build_scheduler.py)',
          '**原生 fixedmix。** FCFS、固定 chunk=256，并开启原生混批。活跃 decode 时它同样扣除 decode 行；与 v1 的可辨识差异是无 decode 时它也受 256 限制。固定组未挂载自定义调度器。[启动脚本](phase34/serve_arm.sh)',
          '**GPU 层。** 原生先将整块 4-bit 权重解包为 FP16，再调用库矩阵乘。旧融合路径只覆盖两个投影的 96–256 行。本次按服务中的四种 K×N 形状（含合并 gate/up、QKV/Z）在真实权重上测试 1–8 的每个行数；同时评估短矩阵直接融合和新 split-K。后者按 K 的 512 元素分段，tile 内解包并相乘，固定次序归并 FP32 部分和，只写部分和与输出。长输入路径改变临时解量化矩阵的物理布局，用库 GEMM 完成乘法。257–511 行与未验证类型/形状走原生。',
          '对每种尺寸使用同一真实权重、固定随机 FP16 激活；候选预热，7 轮打乱顺序、同一流的 HIP 设备事件配对取中位数。在同一投影、同一 M 区间内，仅在所有抽测点都满足逐元素 |误差|≤0.01+0.01×|原生输出| 时参与选择，再比较对原生的几何平均加速比；原生自身也参与。分派仅由微基准决定，没有以留出服务结果挑选阈值。[冻结分派](phase34/overlay/dispatch.json) · [92 点完整表](phase34_tables/microbench.csv)',
          table(['M','down','out','gate/up','QKV/Z'],op_rows),
          '下表每格为生效方法及该区间抽测尺寸的几何平均加速比，均相对原生同尺寸投影。四个数字组成的方法名依次是 tile 的 M、N、K 与每个工作组的 warp 数。',
          table(['投影 (K×N)','1–8','9–32','33–95','96–256','512–4096'],[[f"{n} ({rr[0]['k']}×{rr[0]['n']})",*[f"{r['chosen']} ({r['methods'][r['chosen']]:.2f}×)" for r in rr]] for n in ['down','out','gateup','qkvz'] for rr in [[r for r in dispatch if r['name']==n]]]),
          '## 五、主集阶梯消融与设备复核',
          '本轮重新采集原生 v0 的逐 token ID。前一阶段的原生压力曲线只保存时间点与长度，不能用于逐字一致性判定。以下每组精确匹配同次 v0 的整段 token ID；位置一致率的分母是两串中较长者的长度，长度差计入不一致。TTFT 取客户端实际发送到首 token，ITL 汇总连续序号的相邻接收间隔，分位数取 nearest rank。吞吐按首发到末完成，包含请求耗尽时的排空时间。']
    def summary(rows):
        return table(['配置','实际生成','req/s','输出 tok/s','TTFT P50/P95 秒','ITL P50/P95/Max 秒','KV/Mamba 峰值','一致条数 / 位置一致率','对 v0 吞吐倍率 / 增量 tok/s'],[
            [r['arm'],r['tokens'],fmt(r['req_s'],4),fmt(r['tok_s']),triple(r,['ttft50','ttft95']),triple(r,['itl50','itl95','itl_max']),f"{r['kv_peak']:.0%}/{r['mamba_peak']:.0%}",
             f"{r['exact']}/40 · {r['position_rate']:.1%}",f"{r['tok_s_factor']:.2f}× / {r['tok_s_delta']:+.2f}"] for r in rows])
    text.append(summary([baseline,fixed,sched,ko,full]))
    text.append('KV/Mamba 峰值取各批的原生用量日志，日志分辨率为 0.01。设备 profiler 和两条配对短请求均另行采集。单次主集重放的吞吐差不带统计显著性结论。')
    text.append(f"v1 对 v0：ITL 最大值 {baseline['itl_max']:.2f}→{sched['itl_max']:.2f} 秒，吞吐变化 {pct(sched['tok_s'],baseline['tok_s'])}。v1 对 fixedmix：TTFT P95 {fixed['ttft95']:.2f}→{sched['ttft95']:.2f} 秒，吞吐变化 {pct(sched['tok_s'],fixed['tok_s'])}。v2 在同一调度器上加入算子，输出吞吐 {sched['tok_s']:.2f}→{full['tok_s']:.2f} tok/s；只加算子可达到 {ko['tok_s']:.2f} tok/s。性能与输出偏差分别报告。")
    text.append(f"在同一 AWQ 实现下，从 kernel_only 加上 v1 调度，吞吐变化 {pct(full['tok_s'],ko['tok_s'])}，最长 ITL 为 {ko['itl_max']:.3f}→{full['itl_max']:.3f} 秒，ITL P95 为 {ko['itl95']:.3f}→{full['itl95']:.3f} 秒。这组消融区分了日常间隔与最坏停顿。同一 GPU 内核配固定混批的端到端结果未测量，因此完整方案对原生 fixedmix 的收益不能全部归到动态预算。")
    text.append(table(['调度行数审计','混合步数','混合实测最大行','纯 prefill 超 256 的步数','纯 prefill ≥512 的步数','纯 prefill 最大行'],[[r['split']+' '+r['arm'],r['mixed'],r['mixed_peak'],r['large_prefills'],r['pure_ge512'],r['pure_peak']] for r in matrix if r['round']==1 and r['mixed'] is not None]))
    text.append(f"完整方案第一轮未启用 GPU profiler 的两次重放中，纯 prefill ≥512 的步数分别为主集 {full['pure_ge512']} 与留出 {held('v2_full')['pure_ge512']}。大尺寸布局在端到端重放中的贡献受该形状出现频率限制。下方另用 {lengths[-1]}-token 冷输入检验这条路径。")
    text.append('**GPU Profiler 复核。** 两组均另跑插桩复本，不将 profiler 时间混入吞吐表。并发 decode 仅比较 BS=8 的完整设备步骤；纯 prefill 另外使用主集中同一条冷输入、相同 prompt 长度与 BS=1 配对。分母为设备活动事件累计耗时。大批布局仍有独立的 _unpack，故同时列出原生解包以及加上新布局后的实际独立解包。投影合计包括独立解包、融合、分段归并、布局变换与库 GEMM；库 GEMM 中含其他投影，无法完全分离其精度类型。')
    by_mode=[]
    for arm,source in [('v0','baseline_archive'),('v0','pressure'),('v2_full','pressure')]:
        for mode in ['EXTEND','MIXED','DECODE']:
            grp=[r for r in prof if (r['arm'],r['source'],r['mode'])==(arm,source,mode)]
            if not grp:continue
            def total(k):return sum(r[k]*r['steps'] for r in grp)
            ns=sum(r['steps'] for r in grp);dev=total('device_ms')
            by_mode.append([arm,source,mode,ns,f"{min(r['rows'] for r in grp)}–{max(r['rows'] for r in grp)}",
                fmt(total('standalone_ms')/ns,3),fmt(100*total('standalone_ms')/dev)+'%',fmt(total('projection_ms')/ns,3),fmt(100*total('projection_ms')/dev)+'%'])
    text.append(table(['配置','采集轮','前向模式','步','实际行范围','原生解包 ms/步','设备占比','投影 ms/步','设备占比'],by_mode))
    text.append('采用设备 step 注解包围的事件重新归组。不同组的 EXTEND、MIXED 行数构成可能不同；下表把可对齐的形状单列。')
    text.append(table(['配对形状','组','步数','整步 ms/步','原生解包 ms/步 (%设备)','含新布局的所有独立解包 ms/步','投影合计 ms/步 (%设备)'],[[label,r['arm'],r['steps'],fmt(r['step_ms'],3),f"{r['standalone_ms']:.3f} ({r['standalone_pct']:.2f}%)",fmt(r['all_unpack_ms'],3),f"{r['projection_ms']:.3f} ({r['projection_pct']:.2f}%)"] for label,a,b in pairs for r in (a,b)]))
    for label,a,b in pairs:
        text.append(f"{label}：原生→完整方案的投影耗时变化 {pct(b['projection_ms'],a['projection_ms'])}，整步加速 {a['step_ms']/b['step_ms']:.2f}×。")
    text+=['[逐步 GPU 标签及耗时](phase34_tables/profile_steps.csv) · [各步完整 GPU 算子](phase34_tables/profile_kernels.csv)',
           '## 六、未见请求与重复验证','两轮均在同一份新 40 条输入上验证。第二轮另启服务，按 v2_full、fixedmix、v0 的逆序复测；它增加运行重复次数，独立请求数仍为 40。']
    for rep in [1,2]:
        text+= [f'**留出第 {rep} 轮**',summary([held(a,rep) for a in (['v0','fixedmix','v1_sched','v2_full'] if rep==1 else ['v0','fixedmix','v2_full'])])]
    for other in ['v0','fixedmix']:
        values=[held('v2_full',i)['tok_s']/held(other,i)['tok_s'] for i in [1,2]]
        tt=[held('v2_full',i)['ttft95']/held(other,i)['ttft95'] for i in [1,2]]
        worst=[held('v2_full',i)['itl_max']/held(other,i)['itl_max'] for i in [1,2]]
        text.append(f"相对 {other}，v2 两轮输出吞吐为 {values[0]:.2f}×、{values[1]:.2f}×。首字 P95 的比值为 {tt[0]:.2f}、{tt[1]:.2f}，最长 ITL 的比值为 {worst[0]:.2f}、{worst[1]:.2f}（这两项比值越小越好）。")
    strata=csvrows(p/'corpus.csv')
    text.append(table(['留出轮','来源','配置','平均 TTFT 秒','TTFT P95 秒','逐流最坏 ITL P95 秒','一致条数'],[
        [r['round'],r['corpus'],r['arm'],fmt(float(r['mean_ttft'])),fmt(float(r['ttft95'])),fmt(float(r['worst_itl95'])),f"{r['exact']}/{r['n']}"]
        for r in strata if r['split']=='heldout' and r['arm'] in ('v0','fixedmix','v2_full')]))
    measured=[held('v2_full',i) for i in [1,2]]
    stable=all(r['tok_s']>held(arm,r['round'])['tok_s'] for r in measured for arm in ['v0','fixedmix'])
    text.append(('同一留出负载的两轮中，完整方案输出吞吐均高于两个对照。' if stable else '在该留出负载的两轮中，吞吐未一致超过两个对照。')+
                f"两轮输出一致分别为 {measured[0]['exact']}/40 与 {measured[1]['exact']}/40。该重复验证覆盖一台设备和两个来源，未测其他模型、设备或更长输出。")
    pairs_out=csvrows(p/'paired_output_audit.csv')
    text.append('**贪心稳定性复核。** 同一配置重放也可能因并发批组成变化产生输出分歧。以下另列同调度器加算子前后及同配置跨轮的直接对比；相同前缀 token 截止于各请求首次分歧。')
    text.append(table(['窗口','组 A（轮）','组 B（轮）','完全相同','相同前缀 token / 比对位置'],[
        [r['split'],r['left']+' ('+r['left_round']+')',r['right']+' ('+r['right_round']+')',r['exact']+'/40',r['matching_prefix_tokens']+'/'+r['compared_positions']] for r in pairs_out]))
    text+=['![同负载阶梯消融与强基线](phase34_tables/optimization.png)',
           '[所有绝对差与相对倍率](phase34_tables/matrix.csv) · [分语料延迟](phase34_tables/corpus.csv) · [逐请求输出一致与首个分歧位置](phase34_tables/output_agreement.csv)',
           '## 七、与相关工作的比较及适用边界',
           'Sarathi-Serve（Agrawal 等，OSDI 2024）把长输入分块，使已有 decode 可在同一批继续推进；论文还讨论多 GPU 流水线中更均匀的批次。本项目沿用分块混批思想，比较本机 SGLang 的原生固定 256 混批和“仅在有 decode 时限制总行数”的实现，并单独验证 AMD AWQ 路径。fixedmix 有同机同请求实测；Sarathi-Serve 原系统在此硬件上的性能未测量。论文中的服务容量倍数不作为本机对照。[OSDI 2024 原文](https://www.usenix.org/conference/osdi24/presentation/agrawal)',
           '每份清单各有 40 条，生成预算受筛选范围限制。模型、驱动、四种投影和单卡设备固定。输出 ID 的严格一致与算子容差是两种不同验证，回答语义质量未评测。仅凭设备时间占比不能断定 DRAM 已饱和。报告内的倍率适用于给出的两份负载和各自基线。',
           '## 八、可复现交付与工作说明',
           '完整 AMD 实验入口为仓库中的 `bash experiment/run.sh --all`。在本次运行目录下可执行 `python3 phase34/publish.py` 重建图表与本报告。前置条件、分步命令、GPU 设备使用和原生启动元数据说明见 [环境与步骤](environment.md)。',
           '课程第 49 页要求的真实应用、测量—分析—优化—验证、两个不同层次、相关工作比较、源码、配置、原始/中间/结果数据分别在本文各节和复现目录中列出。选题方向和实验要求由学生提出；本稿中实现、运行、复算与报告撰写由 Codex 辅助完成，此文件由程序根据本次运行生成。']
    (ROOT/'final_report.md').write_text('\n\n'.join(text)+'\n')
if __name__=='__main__': publish()
