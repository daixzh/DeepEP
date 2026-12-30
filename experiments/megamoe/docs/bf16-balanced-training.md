# BF16 在线负载均衡训练

[BalancedBF16Buffer](../python/deep_ep_experimental/megamoe/balancing.py) 支持独立配置源输入回放、逐专家反向流水和跨节点 X 中转。三个选项可按缓冲区组合使用，EP 组内所有 rank 必须传入一致的配置。需要更换策略时，先完成所有待执行的反向，再按相同顺序销毁并重新创建缓冲区。

## 配置

下表适用于在线比例规划训练。启用共享融合时，路由专家使用原生重分发，不能启用独立的源输入回放或跨节点中转。

| 构造参数 | 默认行为 | 开启后的行为 |
| --- | --- | --- |
| `source_replay` | 关闭 | 保存分发前的 X，反向重新分发。直接读取 Home 权重，前反向按需恢复紧凑副本，使用独立的 X 和 dY 区域 |
| `expert_backward_pipeline` | 关闭 | 均衡 SwiGLU 反向行数。在有副本梯度映射且满足内核条件时，按专家 dZ 就绪顺序推进 dX，并按实际行数和矩阵分块调度 dW |
| `expert_backward_stages` | `None` | 开启流水后默认启用全部阶段。可传入非空且不重复的列表或元组，从 `swiglu`（按行均衡）、`dw`（权重梯度分块均衡）、`dx`（逐专家输入梯度）中选择 |
| `compact_replica_weights` | 关闭 | 共享融合、原生重分发时，先确认规划成功，再由调用流预载副本，省去核内副本读取描述符。可独立于反向流水开启 |
| `x_relay` | 关闭 | 将 X 分段发给各远端节点的代理，再由目的卡在节点内合并连续行读取。仅当反向也重分发 X 时才中转反向 X。dY 保持直传 |

### 兼容性

`redispatch_x` 继续控制融合共享专家时的原生重分发，默认开启。非融合时，即使显式传入 `redispatch_x=True`，也不会开启新增路径。启用 `fuse_shared_and_redispatch` 时应关闭 `source_replay` 和 `x_relay`。非共享融合的紧凑副本由 `source_replay` 负责，不需要也不能再设置 `compact_replica_weights=True`。

BF16 训练要求 `api_protocol=16` 和 `balance_protocol=4`。请重新构建并安装完整 wheel。在线规划直接读取 Home 权重，执行缓冲区只存放副本。显式启用源输入回放或共享融合的紧凑预载时，先完成准入再恢复副本。单机保持 `x_relay=False`。

### 共享专家输入和裁剪

使用单独的共享专家输入时，设置 `fuse_shared_and_redispatch=True`，在调用 `balanced_bf16_mega_moe` 时传入 `shared_x`、`shared_l1_weights` 和 `shared_l2_weights`。返回值为路由输出和共享输出。反向回放的是路由输入，两个分支的输入宽度可以不同。共享融合与反向流水或紧凑副本组合时，设置 `redispatch_x=True`、`async_dispatch=False`。扩展必须提供 `bf16_shared_pipeline` 能力。

共享融合的重分发仍使用原来的 X、dY 发布顺序。紧凑模式先确认规划成功，再按物理映射预载副本。反向在调用流恢复权重，不使用核内异步恢复。逐专家 dX 沿用就绪标志和 Gate 复用条件，没有副本梯度映射或形状不符时退回原先的全局等待。选择阶段表示允许相应调度，实际命中仍需结合路由和设备计时确认。

可使用 `tests/bf16/test_balanced_mega_moe.py` 的 `--proportional --save none --expect-schedule 0 --fuse-shared-and-redispatch --expert-backward-pipeline --compact-replica-weights` 验证组合。追加 `--expert-backward-stages swiglu dw` 可单独验证两项均衡。

`activation_clamp` 控制路由专家。新增的 `shared_activation_clamp` 控制共享专家，前反向保持相同设置。省略或传入 `None` 时沿用路由阈值，传入 `0.0` 时关闭共享专家裁剪。正阈值限制 Gate 上界和 Up 的正负范围。独立阈值需要匹配版本的 Python 和 BF16 扩展。

```python
routed, shared = balanced_bf16_mega_moe(
    out, w1, w2, buffer, activation_clamp=10.0,
    shared_x=shared_input, shared_l1_weights=shared_gate_up,
    shared_l2_weights=shared_down, shared_activation_clamp=0.0,
)
```

### 构建与约束

按 [MegaMoE 构建说明](../README.md) 构建，使用以下值覆盖示例中的同名选项。所有 rank 使用同一版 Python、Host 和 Device 代码。

```bash
export DEEPEP_MEGAMOE_UDMA=ON
```

BF16 训练与推理统一使用交错流水。扩展的 `bf16_forward_schedule` 固定返回 `0`，构建时无需额外指定调度。

上游的 `planner_mode` 和 `locality_quota` 可与这些选项一起配置，默认分别为 `"default"` 和 `False`。所有 rank 必须使用相同的规划参数。偏载通信分段开关 `DEEPEP_MEGAMOE_BF16_SKEW_PEER_CUT` 沿用上游默认值，可单独设为 `0` 关闭，不改变回放、反向流水或中转设置。

开启表中任意选项时，需满足以下条件。

- 使用 `planner="moonep_rank_proportional"` 在线规划、BF16 SwiGLU。`hidden` 和 `intermediate_hidden` 为 256 的正整数倍，TopK 为 1 到 32 且不大于逻辑专家数。仍须满足底层 BF16 内核的 UB、路由和容量约束。
- 支持 EP8、16、32、64、128。每卡 Home 专家与副本槽数量相等，每类 1 至 32 个，全组物理槽不超过 2048。
- 使用 `gmm1_save_type="none"`、`gradient_return="tile"`。省略 `udma_stages` 时采用全部五个阶段，显式设置时须为 31。关闭副本权重 UDMA 和 VMM，不传固定计划或远端 Home 权重。
- 开启源输入回放、紧凑副本或逐专家反向流水时，路由专家使用 `weight_layout="canonical"`，由调用流在反向前恢复副本权重，自动关闭核内恢复。开启回放时不要设置外部 `dispatch_rebuilder`。
- 中转要求 EP 跨至少两个节点，同节点 rank 连续，`ranks_per_node` 须为正且整除 EP。每个源 rank 在远端节点选择本地序号相同的代理。单机保持 `x_relay=False`。

#### 形状与调度

- 拷贝按实际 TopK 解码行号。片上空间不足以容纳整批时使用逐行或分列拷贝。中转要求单卡最大输入的字节数不超过无符号 32 位传输长度。
- 逐专家 dX 在各专家释放的 Gate 区间内写入，需要 H 不大于 F、非流式整行归约、有效的副本映射和兼容的权重调度。其余情况使用原有同步 dX。
- SwiGLU 反向按照行宽和可用空间选择批量。32 个 AIC 上 dW1 和 dW2 分别剩 8 和 4 个尾块时按组分配，其他布局复用通用的尾块调度。

### UDMA 建链与中转

默认全量建链，`DEEPEP_MEGAMOE_UDMA_QP_MODE=auto` 和 `dense` 效果相同。在 32 个 Token QP 下可显式选择 `on_demand`（4+8）或 `sparse4w12`（4+12）。`DEEPEP_SHMEM_DENSE_QPS=1` 强制全量建链。以上模式均向 Python 传入 `udma_stages=31`，内部启动参数单独编码队列模式。

按需建链时，每个非本卡对端保留 4 个 Token QP。中转分两步执行。

1. 源卡按代理卡已建链的队列切分 X。每个队列只发送自己的非空分片，并在同一队列等待完成。
2. 目的卡从代理卡读取 X，从源卡读取路由权重。两者各按实际对端的掩码分配任务，分别等待完成。当本卡就是代理卡时，在本地读取 X。dY 仍从原始来源获取。

单机也可使用按需建链。跨节点中转需要有效的多节点拓扑，切换建链模式时应在所有 rank 重新创建通信会话。

### 调用示例

以下示例假设每节点 8 个连续 rank、每卡 8 个 Home 专家。由调用方传入已初始化的 EP 组和足以覆盖实际路由的接收容量。

```python
from deep_ep_experimental.megamoe import BalancedBF16Buffer

def make_buffer(group, max_recv_tokens):
    return BalancedBF16Buffer(
        group, num_experts=group.size() * 8, num_max_tokens_per_rank=8192,
        num_topk=16, hidden=1536, intermediate_hidden=1536,
        replica_slots=8, max_recv_tokens=max_recv_tokens, ranks_per_node=8,
        planner="moonep_rank_proportional", gmm1_save_type="none",
        source_replay=True, expert_backward_pipeline=True, x_relay=group.size() > 8,
    )
```

## 通信窗口与激活显存

每份 BF16 输入按行数 × hidden × 2 字节计算。源输入快照按本次调用的实际行数逐层保存。额外对称窗口按每卡最大行数预留，在同一缓冲区的调用间复用。

| 回放 | 中转 | 增加的对称窗口 | 每卡 8192 行、hidden 1536、8 节点 |
| --- | --- | --- | ---: |
| 关 | 关 | 无 | 0 MiB |
| 开 | 关 | 一份 dY | 24 MiB |
| 关 | 开 | 每节点一份 X | 192 MiB |
| 开 | 开 | 一份 dY 和每节点一份 X | 216 MiB |

数值为窗口布局增量，不含对齐、逐层快照、工作区及其他分配。逐专家反向流水本身不新增对称窗口。直接使用原生接口时，`bf16_buffer_size` 和 `BF16Plan` 的三个开关必须一致。启用中转时，二者的 `ranks_per_node` 也必须一致。Python 接口会自动传递。

源输入回放的反向工作区按调用分配。使用 `gmm1_save_type="none"` 时，重算临时数据放在回放区尾部，dZ 置于反向主工作区，dHp 和 Hp 先后使用单独分配的同一块内存。拆分可以减小单次连续分配的大小，不减少张量本身的总字节数。Host 和 Device 使用相同的布局计算。反向结束后缓存分配器可复用空闲块，显存峰值以整卡物理 HBM 采样为准。

## 验证

### CPU 测试

以下命令从仓库根目录执行，用于检查路径选择、输入保存、权重复用、代理寻址和缓冲布局。C++ 测试需要 POSIX 环境并开启断言。

```bash
export PYTHONPATH="$PWD:$PWD/experiments/megamoe/python${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
tests=experiments/megamoe/tests/bf16
python -m pytest -q "$tests"/test_{balanced_public_api,balancing_plan,balancing_semantics,large_ep_rank_plan,bf16_replay,reference_contract}.py

src=experiments/megamoe/csrc
out=$(mktemp -d)
for case in relay sparse_relay layout; do
    c++ -std=c++17 -O1 -Icsrc -I"$src" -I"$src/kernels/mega_moe" -idirafter "$PWD" \
        "$tests/bf16_training_${case}_test.cpp" -o "$out/$case" && "$out/$case" || exit 1
done
```

### 设备验收

在已安装匹配 wheel 的独立环境中从仓库根目录运行，避免沿用 CPU 测试的 `PYTHONPATH`。以下示例使用单机 EP8、64 个逻辑专家。请将设备列表和端口改为可用值。

```bash
tests=experiments/megamoe/tests/bf16
devices=0,1,2,3,4,5,6,7
shape=(--seq 512 --hidden 1536 --ffn 1536 --topk 16)
case_args=("$devices" "${shape[@]}" --api balanced --source-replay --expert-backward-pipeline --expert-per-rank 8
           --save-gmm1-output none --routing-mode imbalanced)

# ATK 精度验收，需要安装 ATK 依赖
python "$tests/test_mega_moe.py" "${case_args[@]}" --atk --skip performance --atk-ratios 5 1.5 1.5

# 独立性能验收
python "$tests/test_mega_moe.py" "${case_args[@]}" --skip precision --warmup 2 --loops 10

# 均衡接口对照，覆盖均匀、倾斜和多微步逆序反向
ASCEND_RT_VISIBLE_DEVICES="$devices" DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:29863 \
  torchrun --standalone --nproc-per-node=8 "$tests/test_balanced_mega_moe.py" \
  "${shape[@]}" --proportional --home 8 --replica-slots 8 --save none \
  --expect-schedule 0 --source-replay --expert-backward-pipeline --ranks-per-node 8
```

标准入口用 `--api balanced` 选择在线比例规划。省略三个功能参数即可测量同配置的均衡对照组。用 `--source-replay`、`--expert-backward-pipeline`、`--x-relay` 逐项启用，测试跨节点中转时需在多节点上使用 torchrun 和各节点的本地设备列表。默认 `--api functional` 和既有 suite 仍调用普通 BF16 接口。

精度验收检查输出、输入梯度、路由权重梯度、两组专家权重梯度及专家计数。测试在计时窗口外将各卡实际物理槽计数归并到逻辑专家。性能验收沿用前向、反向及完整调用三个 Event 区间。

均衡接口测试启用上述选项后，以保存分发结果的普通 BF16 为对照，核对物理槽计数、数值和多微步逆序反向。不传选项时保留原有外部重分发测试。

两个测试入口均检查实际 autograd 调用的配置。该检查无法证明设备执行了某个内核分支。逐专家调度需要带副本映射的倾斜路由，跨节点中转需在真实多机拓扑上另行验证。
