# 05｜大厂级 Agentic RL 系统架构与工程（Ray + vLLM + Megatron 拓扑）

> 如果面试官问你“怎么部署 Agent 的 RL 系统”，你的回答还停留在“我用 Hugging Face 的 Trainer 开 FSDP”，那说明你大概率没跑过单机以上的集群，直接刷掉。
> 这个章节专门讲**算力调度拓扑、流水线死锁与显存墙**，这才是系统面、工程面的试金石。

---

## 1. 大模型 RL 的 4 个模型与“显存怪兽”

标准的 PPO 包含 4 个完整的巨无霸模型，假设模型基础大小为 $\Phi$：
1. **Actor**：需要做前向与反向传播（存显存占用大户，含梯度、优化器状态：$\sim 16\Phi$ 到 $20\Phi$）。
2. **Critic**：需要前向与反向传播（同 Actor，但常缩小或者与 Actor 共享骨干）。
3. **Ref Model**：冻结权重，只做前向。算纯粹 KL（$\sim 2\Phi$ 到 $\sim 4\Phi$）。
4. **Reward Model**：带 Value Head（冻结，前向）。如果环境是纯规则（编译器、计算器），RM 的显存可省。

如果在单机框架或者朴素 FSDP 下跑（Zero-3），你会发现由于 $N$ 个模型频繁地在 Forward 和 Backward 时触发 `gather` 和释放参数，导致 All-Gather 通信耗时直接压垮吞吐量，最后显卡全在等网卡，Token 生成速度连 2 tokens/sec 都不到。

---

## 2. 业界主流解法：OpenRLHF 的分离部署拓扑结构

大厂（如字节 AML、幻方、阿里通义）的解法是：**大核集群物理切割与高速互联**。
不要把这四个模型挤在几张卡上做 Zero-3 切分。而是利用 **Ray** 进行分布式进程调度，拆出四大角色簇（Cluster）。

### 拓扑图解（以 8 节点 A100/H800 集群为例）：

*   **Train Node (DeepSpeed / Megatron-LM)**：
    *   只管 Actor 和 Critic 的训练。
    *   使用 PP（Pipeline Parallelism）+ TP（Tensor Parallelism）+ Zero-1/2。
    *   **原因**：RLHF 训练是典型的“计算不打满、通信极敏感”的场景。用 Zero-3 跨多机通信成本极速膨胀；用 Megatron-LM 的 3D 并行，保持权重在卡上静态不动，反而是最高效的。
*   **Rollout Node (vLLM / TRT-LLM)**：
    *   只管用当前的 Actor 权重生成样本。
    *   开启 PagedAttention，极致加大 Batch Size。
    *   开启 FP8 KV-Cache。没有任何梯度和优化器状态！
*   **Reference / RM Node**：
    *   部署为纯 Inference 服务，利用 TensorRT/vLLM 进行异步打分和 KL 计算即可。

### 面试核心考点：权重与数据的跨节点 P2P 同步

**面试官杀手问**：“Actor 在 DeepSpeed 更新完了，怎么把几百 G 的权重给到 vLLM 节点做下一轮采样？如果保存 Checkpoint 再加载，时间根本接受不了。”

**满分剧本：**
> “绝不能走 CPU 主存做跳板或者落盘，这会造成 Master 节点的 OOM 或严重网络拥塞。
> 大厂目前的标配是实现一套 **P2P 的张量直传（Tensor-to-Tensor P2P Broadcast）**。
> 我们会绕过 Python 层，在底层使用 NCCL 建立 DeepSpeed 集群和 vLLM 集群的设备通信组（Communicator Group）。DeepSpeed 做完参数更新后，各卡的 Shard 分片直接通过 NVLink 和 RDMA 定点发送给 vLLM 对应 Rank 下被预分配的隔离显存块（Dummy Tensor）中。传输甚至不需要释放 vLLM 的 KV Cache，极大拉升了整体 TPS。”

---

## 3. 面对 Agent 延迟的死锁（Deadlock）与队列工程

### 灾难场景探讨
如果要跑真正的 Agent 环境（比如 Web 操作需要等待浏览器页面加载 2 秒，或者在 Python 沙箱中执行需要 10 秒死循环等待），你的 vLLM 推理节点会发生什么？
**答案：干等（Idle）。由于强耦合的同步等待，你的几千张卡的 GPU 集群因为沙箱的环境反馈，利用率跌到不足 10%。**

### 解决方案：Rollout/Train/Env 完全解耦的基于消息的异步架构
要做到极致压榨，工程上必须做系统改造：
1. **沙箱池化**：使用 **Ray Actor** 包装 Env（环境池化），分配成百上千个廉价 CPU 节点挂在 K8s 上专门跑隔离沙箱。
2. **无状态推理**：vLLM 只做模型的无状态生成（Stateless Generation），不用等当前对话结束，生成完一步 action，立刻将其状态脱水并卸载（Offload），通过中心消息队列（Kafka/Redis）打出去，转头去生成别的请求。
3. **闭环回灌**：纯 CPU 沙箱节点从队列领走 action，执行，算出下一个 state 和 reward，再把完整的 Context 重新塞入 vLLM 的推理队列前缀缓存中（利用 Prefill Cache）。
4. **代价（回到算法本质）**：**这就是强异步导致的 Train-Infer Mismatch。** 这种极致工程方案把系统利用率拉到了 90% 以上，但使得策略严重陈旧。必须请出第 08 章讲的 DAPO/CISPO 以及 TIS/MIS 截断魔法来擦屁股。算法层面补强了纯系统工程的盲区。
