# 实验环境与复现步骤

## 离线核验

在仓库根目录运行 `python3 verify.py`。脚本仅使用 Python 标准库，只读校验[端到端结果](../phase34_tables/matrix.csv)和[微基准结果](../phase34_tables/microbench.csv)。

每个窗口内的时间戳都减去了该窗口首个请求的发送时间，单位为秒。`points` 的每项依次为累计生成 token 数和到达时间。总输出 token 数除以最晚结束与最早发送的时间差得到吞吐。每个请求的首个时间点减去发送时间得到 TTFT。将所有请求内相邻时间点之差汇总，得到 ITL 分布。P95 取升序第 ⌈0.95 × 样本量⌉ 项。算子加速比为原生耗时中位数除以所选算子耗时中位数。

## AMD 真机环境

- AMD Ryzen AI Max+ 395，Radeon 8060S（gfx1151），TP=1。原机为 Ubuntu 24.04.4 LTS，Linux 7.0.0-28-generic，ROCm 7.2.4，HIP 7.2.53211-97f5574fe2，PyTorch 2.9.1+rocm7.2.4.git39497456，SGLang 0.5.24.dev1527+ge4c3f001d。
- 宿主需提供 Bash、Python 3、Docker、curl、sysstat、flock、fuser、ss、sha256sum 及访问 /dev/kfd、/dev/dri 的权限。使用空闲设备，保证端口 31286 可用。容器使用主机网络，服务只监听回环地址。采样需 SYS_PTRACE。制图建议在宿主 Python 准备 Matplotlib。
- 镜像须提前在本地可用，详见[实验机记录的镜像 ID 和摘要](../measurements/image.txt)。脚本按镜像 ID 调用，依赖其中的 PyTorch、Triton、safetensors、pyarrow、transformers、py-spy 和 SGLang。调度器和 AWQ 补丁生成前均校验上游文件的 SHA-256。
- 服务配置为 AWQ 4-bit、group 128、FP16、Triton attention、PyTorch sampling、上下文 8192、KV 池 4096 token、55 个 Mamba 槽、静态内存比例 0.65、最大并发 8、FCFS。[启动脚本](phase34/serve_arm.sh)只在本地配置副本追加合并投影例外，详见[配置差异及校验值](../measurements/model-metadata.json)。

## 准备真机输入

按各自使用条款取得模型与 WildChat、LMSYS 原始 Parquet 数据。目录结构需匹配采样脚本。

```text
~/sglang-qwen35-27b-20261116/
├── Qwen3.5-27B-AWQ/
│   ├── config.json
│   ├── model.safetensors.index.json
│   └── 模型分片及 tokenizer 文件
└── public-cache-20261127/data/
    ├── train-*.parquet             (WildChat)
    └── lmsys/data/train-*.parquet  (LMSYS)
```

从仓库根目录进入实验目录，在没有既有清单的副本中运行以下命令。

```sh
cd experiment
bash freeze.sh
bash phase34/freeze_heldout.sh
sha256sum -c ../measurements/manifests.sha256
bash run.sh --all
```

主集和留出集的采样种子分别为 261206 和 261207。原归档没有给出能够唯一定位全部上游文件的下载版本。若语料分片、顺序或 tokenizer 不同，生成清单可能与原实验不同。入口会校验历史哈希并在不一致时停止。两份本地清单包含真实对话，仅供本地实验使用。

## 运行过程与局限

脚本在 `experiment/reproductions/run.*` 新建目录，执行原生压力曲线、三层剖析、调度与算子对照、留出集复测并生成本次运行的报告。原始测量代码见 [replay_ids.py](phase34/replay_ids.py)，统计口径见 [metrics.py](phase34/metrics.py)。实验运行时无需调用外部 AI 服务。

公开版从原归档的全量流程改编，移除了复制历史启动日志的步骤，并单独提供离线核验工具。原实验在上述设备完成。公开版入口没有重新在该设备上跑过，镜像和语料指定版本的可获取性也未验证。新运行生成的程序报告与仓库根目录的课程报告分开存放。
