# MegaMoE 稀疏按需建链（Sparse On-Demand QP）原理与框架侧适配指南

本文档面向接入 DeepEP / MegaMoE 训练算子（BF16 与 W8A8，含 Pure 与 FlexBal 路径）的训练框架侧（MindSpeed / Megatron / FSDPTurbo 等）及集群部署人员，说明：

1. 大规模 EP（如 EP64 / EP128）下 SHMEM 初始化建链慢的根因与稀疏按需建链原理；
2. 本次 DeepEP + SHMEM 联合改造内容与环境变量控制；
3. **框架侧与部署环境所需配合的适配项**（以及明确无需改动的部分）。

---

## 一、背景与优化原理

### 1.1 问题根因

在改造之前，MegaMoE 训练初始化走全量稠密 UDMA 建链（未调用 `aclshmemx_set_udma_peer_qp_masks`）：

- 纯 Token 路径（BF16 Pure / W8A8 Pure / 非权重 UDMA 模式）对全部 `N - 1` 个对端建立全部 `32` 条 QP（EP64 每卡 `2,016` 条，EP128 每卡 `4,064` 条）；
- 开启 FlexBal 副本权重 UDMA（W8A8 FlexBal 非 `owner_push` 默认开启、BF16 `BalancedBF16Buffer.fast()` 开启）后，QP 数进一步扩展至 `56` 条（EP64 每卡 `3,528` 条，EP128 每卡 `7,112` 条，全域超 `91` 万条有向逻辑通道）。

SHMEM 建链阶段需为每条 `(peer, qp)` 创建并等待 HCOMM Channel 就绪，数千条全稠密连接叠加跨机握手会导致首 step 前初始化耗时达到分钟级甚至触发超时。

### 1.2 稀疏按需建链机制

参考 DeepEP Direct Global Clos 的对称分组与 SHMEM `udma-on-demand-qp0` 能力，本次在 **SHMEM + DeepEP Runtime + MegaMoE 设备核** 三层完成了联合改造：

1. **SHMEM 层（统一发布补丁 `third-party/patches/shmem-udma-port-weighted-qps.patch`）**：
   - 合入 `udma-on-demand-qp0`：支持通过既有两参接口 `aclshmemx_set_udma_peer_qp_masks(masks, count)` 按 peer 省略不必要的 QP0，并保留未建链 QP 的设备侧安全断言（访问未建链 slot 立即报错）。
   - **解除稀疏 mask 与 24:8 端口加权选路（`udma_port_weighted_qps`）的互斥**：先按逻辑 QP ID 分配宽/窄平面（保持 3:1 端口配额并做全网双端路由校验），再按 `peer_qp_masks` 仅创建选中通道。
2. **Host/Device 统一稀疏通信计划（`csrc/runtime/megamoe_udma_plan.hpp`）**：
   - 基于对称异或分组 `d = rank ^ peer`，将每个跨机 peer 固定映射到对称的逻辑 QP 子集，确保全网满足 `masks[a][b] == masks[b][a]` 与共享 Jetty 单生产者独占 SQ 约束。
   - 多机场景下同机 peer（`rank / ranks_per_node == peer / ranks_per_node`）数据面改走 MTE，仅在 SHMEM mask 中保留 1 bit 对称锚点以满足非零约束。
   - **跨机通道数降幅**（对比原 32 / 56 QP 稠密模式，多机 `ranks_per_node=8`）：

| 模式（`DEEPEP_MEGAMOE_UDMA_QP_MODE`） | 每跨机 peer Token QP（+权重 QP） | EP32 每卡通道<br>（纯 Token / 含权重） | EP64 每卡通道<br>（纯 Token / 含权重） | EP128 每卡通道<br>（纯 Token / 含权重） | 相对 56 QP 稠密降幅（EP64 / EP128） |
|---|---:|---:|---:|---:|---:|
| `dense`（历史默认） | 32 (+24) | 992 / 1,736 | 2,016 / 3,528 | 4,064 / 7,112 | 0% |
| `on_demand` / `sparse4`（**当前默认**） | 4 (+4) | **103 / 199** | **231 / 455** | **487 / 967** | **-87.1% ～ -93.5%** |
| `sparse2` | 2 (+2) | **55 / 103** | **119 / 231** | **247 / 487** | **-93.2% ～ -96.6%** |
| `sparse1` | 1 (+1) | **31 / 55** | **63 / 119** | **127 / 247** | **-96.5% ～ -98.2%** |

> 说明：在 `on_demand`（`sparse4`）下，每个跨机 peer 独占 1 个完整 quartet（3 条宽平面 + 1 条窄平面），单 peer 热点也能保持精确 3:1 宽窄配比与 4 核并发；`sparse2` / `sparse1` 在整卡维度同样严格保持 3:1 宽窄配比。

3. **设备核层（BF16 Pure / BF16 FlexBal / W8A8 Pure / W8A8 FlexBal）**：
   - Forward Dispatch、Forward Combine、Backward dY Dispatch、Backward X Replay、Backward dX Combine 以及 FlexBal 副本权重拉取 / Owner dW GET 全部按对称所有权分工执行，保持原有行布局、量化分组、GEMM 累加与梯度归约顺序不变（`save=bf16` 逐 bit 一致）。

---

## 二、框架侧无需改动的部分

以下接口与行为 **100% 保持向后兼容，框架侧无需修改模型代码或算子调用方式**：

- 公开 Python 类与函数签名：`SymmBuffer`、`BalancedBF16Buffer`、`FlexBalTrain`、`bf16_mega_moe`、`balanced_bf16_mega_moe`、`fast_bf16_mega_moe`、`prepare_*_weights`、`register_w8a8_weights` 等完全不变；
- 协议版本与 Autograd 契约不变（BF16 协议 6、W8A8 协议 16，`save_gmm1_output="bf16"`、`shared_gmm1_save_type="bf16"`）；
- `SymmetricWeightArena` 权重注册与生命周期语义不变；
- 稀疏模式开关与 mask 生成完全由 DeepEP Runtime / Session 内部自动完成。

---

## 三、框架侧与部署侧需要配合的适配项

### 3.1 升级并对齐 SHMEM SDK 与 DeepEP Wheel（必须）

- **全集群所有节点**必须统一使用基于本仓最新 `third-party/patches/shmem-udma-port-weighted-qps.patch` 重新构建的 SHMEM SDK 与对应 DeepEP wheel：
  ```bash
  python scripts/build_shmem.py --rebuild
  python scripts/record_shmem_sdk.py --sdk third-party/shmem/install/shmem --check --require-release-patch
  ```
- wheel 内置打包的 `deep_ep/.libs/libshmem.so` 等运行库已包含该补丁；若框架启动脚本显式设置了 `LD_LIBRARY_PATH` 指向外部旧版 SHMEM 库，**必须移除旧路径或同步更新外部 SHMEM SDK**，否则可能因旧版 `aclshmemx_set_udma_peer_qp_masks` 拒绝省略 QP0 或禁用 24:8 端口加权而初始化失败。
- DeepEP 编译期会检查 `ACLSHMEM_HAS_UDMA_ON_DEMAND_QP0` 与 `ACLSHMEM_HAS_UDMA_SPARSE_PORT_WEIGHTED_QPS` 宏，旧版头文件下开启稀疏模式会立即报错提示重建 SDK。

### 3.2 正确传入 EP 通信域与 `ranks_per_node`（必须）

- 创建 `SymmBuffer` / `BalancedBF16Buffer` 时：
  - `group` 必须对应真实的 EP 通信域（`world_size` 与 `rank` 为该 EP 组内的大小与编号）；
  - **`ranks_per_node` 必须准确反映该 EP 通信域在单台物理机上连续排列的卡数**（典型 8 卡机连续 EP 传 `ranks_per_node=8`）。
- **重要边界**：
  - 若当前部署中单个 EP 通信域在同一台机器上并非连续 8 卡（例如每机仅占 4 卡、或采用交错/跨机非连续 EP 编排），**请勿硬编码传 `ranks_per_node=8`**，应传入该 EP 组在单机上的实际连续卡数，或在无法保证连续同机映射时传 `ranks_per_node=0`（传 `0` 时系统将所有 `peer != rank` 均视为远端 UDMA，避免误判同机 MTE）。

### 3.3 跨层复用 `SymmBuffer` / SHMEM Session（强烈建议）

- 同一个 EP 通信域内的所有 MoE 层应**共享同一个 `SymmBuffer` / `BalancedBF16Buffer` 实例**，通过 `symmetric_weight_layers` 参数统一注册多层权重，**切勿为每一层 MoE 单独创建或反复销毁/重建 `SymmBuffer`**。
- 重复创建销毁 SHMEM Session 会导致全网串行重复执行多轮建链，直接放大首 step 前初始化耗时。

### 3.4 统一环境变量配置与超时参数（建议核对）

1. **稀疏模式环境变量**（**所有 rank 必须保持一致**，Session 初始化前会执行全网 collective 校验，不一致将直接报错退出）：
   - `DEEPEP_MEGAMOE_UDMA_QP_MODE`：
     - 未设置或 `on_demand` / `sparse` / `sparse4` / `4`：**默认模式**，跨机每 peer 4 条 QP（推荐首选，兼顾建链速度与热点 MFU）；
     - `sparse2` / `2`：跨机每 peer 2 条 QP（建链通道再减半，适合超大规模 EP128/EP256 追求极限建链速度时选用）；
     - `sparse1` / `1`：跨机每 peer 1 条 QP（最低通道数）；
     - `dense` / `0`：回退历史全量稠密模式（用于排查定位或 A/B 对比）。
   - `DEEPEP_SHMEM_DENSE_QPS=1`：全局强制回退稠密模式（优先级高于 `DEEPEP_MEGAMOE_UDMA_QP_MODE`）。
   - 若外部仅设置了 `DEEPEP_CLOS_QP_MODE=on_demand`，MegaMoE 同样处于默认的 `on_demand` 稀疏模式，无需重复配置。
2. **启动日志核验**：
   - 临时开启 `SHMEM_LOG_LEVEL=INFO` 后，在初始化日志中检查：
     ```text
     Create hcomm channels success, totalChannelNum = <N>, qpNumPerPeer = <32|56>, peerQpMasksEnabled = 1, qp0Channels = <M>, channelMode = Direct, peersWithoutQp0 = <K>
     ```
   - 确认 `peerQpMasksEnabled = 1` 且 `totalChannelNum` 与上表一致即可确认稀疏按需建链已生效。
3. **超时参数对齐**：
   - `SymmBuffer(..., timeout=...)`（默认 `120` 秒）、`SHMEM_UDMA_CONNECT_TIMEOUT_MS`（SDK 默认 `600000` ms）以及框架侧分布式 ProcessGroup 超时应保持一致，确保所有 rank 同时进入 `SymmBuffer` 初始化，避免慢 rank 等待触发假超时。

---

## 四、实机验证记录

在 Ascend950DT（单机 8 卡 EP8，启用 SHMEM 稀疏按需 QP0 + 24:8 端口加权统一补丁，且保留未建链 QP 设备侧安全断言 `assert_qp_params_valid`）上完成了全四条训练路径（**BF16 Pure / BF16 FlexBal / W8A8 Pure / W8A8 FlexBal**）× 四种模式（`dense` / `on_demand(sparse4)` / `sparse2` / `sparse1`）的端到端实机验证（2 步 70% 热点倾斜路由 + 融合共享专家 + `save_gmm1_output="bf16"` / `shared_gmm1_save_type="bf16"`）：

### 4.1 EP8 建链耗时、通道数与逐 bit 精度验证

| 训练路径 | 模式 | `udma_qps` | SHMEM 通道数<br>(`totalChannelNum`) | `qp0Channels` / `peersWithoutQp0` | 初始化耗时 (max) | 相对 `dense` 加速 | 8 卡 × 2 步 × 7 项输出/梯度<br>逐 bit 对比（`y/dx/dp/dw1/dw2/sdw1/sdw2`） |
|---|---|---:|---:|---:|---:|---:|---|
| BF16 Pure | `dense` | 32 | 224 | 7 / 0 | 4.297 s | 1.00× | 基准 |
| BF16 Pure | `on_demand` (`sparse4`) | 32 | **28** (-87.5%) | **0 / 7** | **1.369 s** | **3.14×** | **0 bit 偏差** |
| BF16 Pure | `sparse2` | 32 | **14** (-93.8%) | **0 / 7** | **1.271 s** | **3.38×** | **0 bit 偏差** |
| BF16 Pure | `sparse1` | 32 | **7** (-96.9%) | **0 / 7** | **1.241 s** | **3.46×** | **0 bit 偏差** |
| BF16 FlexBal (`fast`) | `dense` | 56 | 392 | 7 / 0 | 7.095 s | 1.00× | 基准 |
| BF16 FlexBal (`fast`) | `on_demand` (`sparse4`) | 56 | **56** (-85.7%) | **0 / 7** | **1.729 s** | **4.10×** | **0 bit 偏差** |
| BF16 FlexBal (`fast`) | `sparse2` | 56 | **28** (-92.9%) | **0 / 7** | **1.510 s** | **4.70×** | **0 bit 偏差** |
| BF16 FlexBal (`fast`) | `sparse1` | 56 | **14** (-96.4%) | **0 / 7** | **1.413 s** | **5.02×** | **0 bit 偏差** |
| W8A8 Pure | `dense` | 32 | 224 | 7 / 0 | 4.528 s | 1.00× | 基准 |
| W8A8 Pure | `on_demand` (`sparse4`) | 32 | **28** (-87.5%) | **0 / 7** | **1.383 s** | **3.27×** | **0 bit 偏差** |
| W8A8 Pure | `sparse2` | 32 | **14** (-93.8%) | **0 / 7** | **1.283 s** | **3.53×** | **0 bit 偏差** |
| W8A8 Pure | `sparse1` | 32 | **7** (-96.9%) | **0 / 7** | **1.187 s** | **3.81×** | **0 bit 偏差** |
| W8A8 FlexBal | `dense` | 56 | 392 | 7 / 0 | 7.247 s | 1.00× | 基准 |
| W8A8 FlexBal | `on_demand` (`sparse4`) | 56 | **56** (-85.7%) | **0 / 7** | **1.896 s** | **3.82×** | **0 bit 偏差** |
| W8A8 FlexBal | `sparse2` | 56 | **28** (-92.9%) | **0 / 7** | **1.526 s** | **4.75×** | **0 bit 偏差** |
| W8A8 FlexBal | `sparse1` | 56 | **14** (-96.4%) | **0 / 7** | **1.437 s** | **5.04×** | **0 bit 偏差** |

### 4.2 大 Shape（`H=7168, F=2048, seq=2048, topk=6`）EP8 热点步耗时 A/B 验证

| 训练路径 | `dense` 中位步耗时 | `on_demand` (`sparse4`) 中位步耗时 | `sparse2` 中位步耗时 | 结论 |
|---|---:|---:|---:|---|
| BF16 Pure | 19.856 ms | **19.873 ms** (+0.08%) | 20.036 ms | 与稠密持平 |
| BF16 FlexBal (`fast`) | 13.800 ms | **13.559 ms** (-1.75%) | 13.519 ms | 略优 |
| W8A8 Pure | 12.005 ms | **11.982 ms** (-0.19%) | 12.025 ms | 与稠密持平 |
| W8A8 FlexBal | 12.659 ms | **13.075 ms** (+3.29%) | 14.461 ms | `on_demand(sparse4)` 明显优于 `sparse2`，验证其作为默认档位的合理性 |

### 4.3 单元测试与拓扑完备性验证

- `tests/runtime/megamoe_udma_plan_test.cpp`（已接入 `tests/runtime/test_native_lifecycle.py`）：穷举验证 EP8 / 16 / 24 / 32 / 48 / 64 / 96 / 128 × 32/56 QP × `sparse4/2/1` 的全网 mask 对称性、同机 MTE + 1 bit 锚点、核级双射所有权及精确 3:1 宽窄配比。
- `tests/runtime/test_native_lifecycle.py` 与 `experiments/megamoe/tests/test_megamoe_runtime.py` 全量通过。
- 注：更大规模跨机 EP32 / EP64 / EP128 建链耗时与整网 MFU 对比可在整网环境按第三节适配步骤直接复验（可通过 `DEEPEP_MEGAMOE_UDMA_QP_MODE=dense` 与默认 `on_demand` / `sparse2` 一键 A/B 对比）。
