# 面向单卡统一内存 AMD GPU 的多轮对话大模型推理全栈性能优化

[研究报告](final_report.md) · [实验配置与复现](experiment/environment.md) · [结果总表](phase34_tables/matrix.csv) · [离线核验脚本](verify.py)

在 Radeon 8060S 上用 SGLang 运行 Qwen3.5-27B-AWQ 时，新请求的长输入会让正在生成的对话停顿多久？能否在缩短停顿的同时提高吞吐？

本项目在调度层限制混合批的总行数，在 GPU 层融合 AWQ 解量化与矩阵乘。主集并发 8 时，输出吞吐从 **9.47 提升到 33.08 tok/s**，首 token 等待时间 P95 从 **30.00 降到 7.91 秒**，相邻 token 间最长停顿从 **9.52 降到 0.70 秒**。

## 复核结果

在仓库根目录运行以下命令。只需 Python 3.9 或更高版本，无需 GPU、模型或网络。

```sh
python3 verify.py
```

脚本从[逐请求相对计时](measurements/timing.jsonl)计算吞吐、首 token 延迟（TTFT）和相邻 token 间隔（ITL），并从[算子计时样本](measurements/microbench.jsonl)重新计算各测试点的中位数与加速比。与两份 CSV 一致时，最后一行为 `PASS: 12 windows, 480 request timings, 92 kernel benchmark points`。480 条计时来自同一批请求在不同配置和轮次下的重复测量，主集、留出集各有 40 条独立请求。

## 两层优化分别带来了什么

主集每组使用相同的 40 条请求，生成 3,172 个 token。延迟单位为秒。

| 配置 | 改动 | 输出 tok/s ↑ | TTFT P95 ↓ | ITL P95 ↓ | 最长停顿 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| `v0` | 原生，无混批 | 9.47 | 30.00 | 1.216 | 9.520 |
| `fixedmix` | 原生固定 256 混批 | 10.11 | 21.26 | 0.969 | 1.098 |
| `v1_sched` | 仅动态混批预算 | 9.41 | 30.87 | 1.257 | 2.312 |
| `kernel_only` | 仅替换 AWQ 算子 | 29.97 | 8.62 | **0.495** | 5.897 |
| `v2_full` | 动态混批预算与 AWQ 算子 | **33.08** | **7.91** | 0.615 | **0.701** |

单独替换算子贡献了大部分吞吐提升。再加入混批，最长停顿从 5.897 秒降到 0.701 秒，ITL P95 则由 0.495 秒升至 0.615 秒。单独使用动态预算的主集吞吐低于原生固定混批。实验未测固定混批搭配定制算子的组合，无法据此判断动态预算在相同算子条件下是否更好。

完整方案相对 `v0` 的主集吞吐为 **3.49×**。在留出集两轮测试中，相对 `fixedmix` 分别为 **3.34× 和 3.35×**。与同轮 `v0` 比较，完整方案的贪心输出在主集有 39/40 条完全一致，留出集两轮分别为 40/40、39/40。详见[输出对照](phase34_tables/output_agreement.csv)。未评测语义质量。

![主集及留出集第一轮的吞吐与延迟对比](phase34_tables/optimization.png)

## 从测量到验证

| 步骤 | 代码与证据 |
| --- | --- |
| 测量原生服务 | [并发 1、2、4、8 的压力曲线](tables/pressure.png) · [汇总数据](tables/curve.json) |
| 定位瓶颈 | [请求停顿](tables/diag-itl.csv) · [GPU 分组统计](phase34_tables/profile_groups.csv) · [逐步算子耗时](phase34_tables/profile_kernels.csv) |
| 调度层 | [SGLang 补丁生成器](experiment/phase34/build_scheduler.py) 在有活跃 Decode 时将混合批限制为 256 行，8 条 Decode 最多可搭配 248 行 Prefill |
| GPU 层 | [Split-K](experiment/phase34/kernel/compact_awq.py) · [Tile](experiment/phase34/kernel/fused_tile.py) · [布局调整](experiment/phase34/kernel/layout_ops.py) · [分派规则](measurements/dispatch.json) |
| 验证 | [算子微基准](phase34_tables/microbench.csv) · [逐请求指标](phase34_tables/requests.csv) · [分语料结果](phase34_tables/corpus.csv) |

## 数据与复现范围

公开版保留计时样本、分析表、实验代码与环境说明。真实对话、生成 token ID、主机进程快照、完整日志和原始 GPU trace 未随仓库分发。语料访问条件见 [LMSYS 数据集条款](https://huggingface.co/datasets/lmsys/lmsys-chat-1m#lmsys-chat-1m-dataset-license-agreement)。完整实验需要自行准备有权使用的语料、指定镜像、模型和匹配的 AMD 硬件，详见[真机步骤](experiment/environment.md)。公开版的离线核验只复算计时指标，输出一致性和 GPU 剖析使用原实验记录。
