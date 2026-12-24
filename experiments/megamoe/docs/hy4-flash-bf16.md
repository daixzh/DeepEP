# HY4-Flash 64 卡 BF16 融合算子

本分支基于 [FlexBal ba28c4ac](https://github.com/WanhaoZhang/DeepEP/commit/ba28c4ac614363f31e194355ed63b5fae12f34a6)，仅移植 HY4-Flash 历史最快组 `coal0` 使用的 MegaMoE + MoonEP 优化。保留基线的通用接口与原始 `moonep_rank_proportional` 在线规划器。改动范围限于算子库及其 Python 训练接口。

## 保留的优化

| 环节 | 实现 |
|---|---|
| 专家权重 | 直接读取 Home 权重。副本使用跨层复用的紧凑缓冲，在前向和反向各按映射恢复。跨前反向保留的私有副本权重为 0 对，物理副本槽仍可用。 |
| 低显存回放 | 每层只快照分发前的源 X，每卡 24 MiB。反向给 X 和 dY 分配独立区域，合并跨卡同步。 |
| 反向流水 | 按专家的 dZ 就绪状态推进 dX，SwiGLU 反向按行均分、每块 14 行。根据实际行数和矩阵分块均衡 dW1、dW2。 |
| UDMA 传输 | 批量提交读请求，每批最多 32 条。连续行合并传输，分别保证 X 和路由权重的完成顺序。 |
| 跨机中转 | 只中转 X。每个源 rank 将 X 分段发送至每个远端节点上相同本地序号的固定代理。目的卡在节点内合并连续行请求。dY 维持直传。 |

## 启用条件

使用 `DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0` 和 `DEEPEP_MEGAMOE_UDMA=ON` 重新编译 Host 和 Device。所有 rank 加载同版 Python 和动态库，在初始化进程前统一设置以下开关。

```bash
export HY4_P0_RELAY=x
```

这是唯一新增的运行时开关。设为 `off` 或取消设置会关闭这套中转和紧凑回放路径。部分传输与向量核优化仍按输入形状生效，严格复现原始基线需重新构建 `ba28c4ac`。

目标拓扑为 EP64，每节点 8 个连续 rank，32 个 AIC 组。每卡在对称窗口为中转 X 预留 192 MiB，为本地 dY 另留 24 MiB。使用自然路由，调用 `BalancedBF16Buffer` 时不传固定 plan 或远端 Home 权重。

| 参数 | 历史最快组 |
|---|---|
| 逻辑专家 / 每卡 Home / 每卡副本槽 / TopK | 512 / 8 / 8 / 16 |
| 输入行数 / hidden / intermediate_hidden | 8192 / 1536 / 1536 |
| planner | `moonep_rank_proportional` |
| gmm1_save_type / gradient_return | `none` / `tile` |
| num_max_tokens_per_rank / max_recv_tokens | 8192 / 151552 |
| udma_stages / replica_weight_udma | 31 / False |
| save_dispatched_x / fuse_shared_and_redispatch | True / False |

## 训练精度

DeepEP 负责 BF16 路由专家计算。FSDPTurbo 独立控制 Attention 线性层的量化。下列片段摘自历史训练配置，省略了无关字段。

```yaml
distributed:
  ep_plan:
    dispatcher: mega_moe
    mega_moe_precision: bf16
quantization:
  quantization_plan:
    quant_recipe: mxfp8
    quant_format: E4M3
    block_size: 32
    converters: [quantize.linear.mx]
    quant_gmm: false
    quant_apply_modules: ["model.language_model.layers.{0-41}"]
    enable_fsdp_low_precision_all_gather: false
    extra_args:
      weight_layout: out_first
      linear_apply_modules:
        - model.language_model.layers.{0-41}.self_attn.gate_proj
        - model.language_model.layers.{0-41}.self_attn.o_proj
```

MXFP8 仅选择第 0 至 41 层自注意力中的两个线性投影。该配置未开启专家 GMM 量化。若要关闭这两处投影的 MXFP8，在训练 YAML 中删除上述 `quantization` 段即可，无需切换或重编算子。关闭后需重新建立性能基线。

## 历史性能与验证范围

原实验采用随机初始化、MBS 2、GA 8、序列长度 4096 和上述精度。每组单次运行 7 步，取 rank 0 第 3–4 步均值。融合直传对照为 31.694 秒/步，`coal0` 为 **28.330 秒/步**，耗时下降 **10.62%**。后者全卡间隔采样的最高进程显存为 90.425 GiB，分配重试为 0。两组均已启用逐专家流水、SwiGLU 和 dW 均衡。该降幅反映固定中转、二跳合并和取消私有副本权重保留的组合效果。

以上数据来自精简前的实验版本。精简版需在 Ascend 上重新验证编译、梯度、同步及整网性能。以下 CPU 测试在仓库根目录运行，覆盖路径选择、输入快照、权重复用、代理寻址、中转顺序、合并请求与缓冲布局。C++ 测试需要 POSIX 环境并开启断言。

```bash
export PYTHONPATH="$PWD:$PWD/experiments/megamoe/python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
tests=experiments/megamoe/tests/bf16
python -m pytest -q "$tests"/test_{balanced_public_api,balancing_plan,balancing_semantics,large_ep_rank_plan,hy4_replay}.py

src=experiments/megamoe/csrc
out=$(mktemp -d)
for case in relay layout; do
    c++ -std=c++17 -O1 -I"$src" -I"$src/kernels/mega_moe" -idirafter "$PWD" \
        "$tests/hy4_${case}_test.cpp" -o "$out/$case" && "$out/$case" || exit 1
done
```
