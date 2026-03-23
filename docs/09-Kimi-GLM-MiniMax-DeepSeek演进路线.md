# 09｜独角兽之战：Kimi / GLM / MiniMax / DeepSeek 技术演进路线图（硬核架构拆解）

> 面试如果被问到“这几家国产大厂在 RL 和 Agent 路线上的根本差异是什么？”，千万不要只回“大家都在做 PPO”，这种回答显得没有业务感和论文追踪能力。
> 本章将从**底层架构（Attention机制 / 路由）**、**强化学习核心范式** 和 **Agent 能力构建** 三个维度，拆解出这四家 AI 独家兽的硬核技术树。

---

## 1. DeepSeek (幻方)：纯粹 RL 与 MoE 极致工程

**核心哲学**：不迷信 SFT 数据标注，相信 RL 强化学习能激发出涌现能力；极致压榨系统层面的 MoE 和 Attention 计算效率。

### 📌 架构层：MLA 与 DeepSeekMoE 的协同发力
*   **MLA (Multi-Head Latent Attention)**：这是 DeepSeek-V2/V3/R1 引以为傲的核心。为了解决 Agent 长上下文（十几万 Token）下的 KV-Cache 内存墙，MLA 把 Key 和 Value 联合压入一个极低维度的隐层向量（Latent Vector），附带 RoPE 后再还原。
    *   *面试谈资*：通常的 MQA/GQA 只能压榨 KV 头数，而 MLA 成功把 1/KV 显存缩减做到了极致，这也是为什么 DeepSeek 的推理服务能做到极度白菜价的硬件基础。
*   **DeepSeek MoE 的细粒度路由 (Fine-Grained Routing)**：
    *   有别于传统 Mixtral 的 8 选 2，V3/R1 采用例如 256 选 8 的超细粒度路由，并配有极少量的独占“Shared Experts（共享专家）”。
    *   *硬核点*：在训练 R1 时，为了防止路由坍塌，引入了 **Auxiliary Loss-free Load Balancing（无辅助损失的负载均衡）**。通过在路由逻辑中对偏离期望的概率动态插入 Bias，而不在整体 Loss 中粗暴增加均衡损失函数，极大提升了模型训练的主干稳定性。

### 📌 Agent / RL 层：GRPO 与无约束环境寻优
*   完全抛弃了需要同样庞大 Critic 的 PPO 框架，采用了 Group Relative Policy Optimization (GRPO)。
*   **R1-Zero 的启示**：最恐怖的是，DeepSeek 仅通过冰冷的“规则验证器”（比如代码编译器、数学答案核对器），不提供任何人工 SFT（少到可以忽略），依靠大规模探索，让模型自己领悟到了“回溯”、“验证”、“思考”、“顿悟（Aha Moment）”。这验证了数学与代码此类 Agent 逻辑天然是对准（Alignment）的终极锚点。

---

## 2. MiniMax (稀宇科技)：线性复杂度的逆袭与 Agent-Native 扩张

**核心哲学**：Transformer 并非宇宙尽头，无限长度的 Agent 需要线性时间复杂度的基础大模型。

### 📌 架构层：Lightning Attention 与 Linear RNN
*   **abab6.5 / MiniMax-01 家族技术**：摒弃了 $O(N^2)$ 复杂的经典 Attention，转而采用了更接近于 Mamba/RWKV 星系的 Linear RNN 变体模型。
*   **Lightning Attention**：通过特殊的右乘并行计算律和衰减系数限制，实现了 $O(N)$ 甚至接近常数级的推理吞吐。
    *   *面试谈资*：为什么要做 Linear RNN？因为对于类似“角色扮演（Roleplay）Agent”或“伴随式数字人”，它们可能需要记住数百次历史对话序列。传统的 KV-Cache 长度会把 GPU 压垮，而 Linear RNN 的隐状态更新模式能保持恒定开销。

### 📌 Agent / RL 层：CISPO 的软策略隔离
*   MiniMax 在强化学习对齐上，率先关注到了异步系统里的错配危机。并提出了 **CISPO** 算法。
*   不同于传统的 Token-level Clip 截断导致样本大面积损耗，CISPO 更注重在 Policy Update 中对 Importance Sampling 的底层扰动予以缓冲，并且在并行系统下让生成管道（Inference Pipe）与训练管道能更加激进地脱钩运行而不过拟合。

---

## 3. Kimi (月之暗面)：长文本长线规划的降维打击

**核心哲学**：无损长上下文是一切复杂 Agent 任务的基础底座；海量有效 Synthetic Data (合成数据) 填补强化学习真空。

### 📌 架构层：长文本外推 (Context Scaling)
*   早期采用基于 RoPE (旋转位置编码) 的数学魔法（如 YaRN、Dynamic NTK-aware interpolation 机制扩展），实现了无损的 20万，甚至 200万 Token 支持。
*   *硬核防身*：如果面试官问“Kimi 的超长文是否只是做了简单的位置编码插值？”，可以回答：“不全是。为了防止长文在层间传递衰减，Kimi 极有可能在极深层网络引入了块级别的注意力跨度调整（Block-wise Attention），并结合基于预测密度的 KV 丢弃算法（即对于预测当前 Token 贡献弱的历史 KV 节点在推理时淘汰），虽然不开源，但大厂对标测算通常认为做过了类似处理。”

### 📌 Agent / RL 层：自对弈与自我总结 (Rumination / Reflexion)
*   **RLHF + Kimi K2 的探索**：Kimi 极度依赖大模型在特定环境下的“自博弈（Self-Play）”。让大模型扮演 User、Environment 甚至 Reward Model 本身。
*   通过让 Kimi 生成带有中间过程的草稿（Scratchpad），它形成了类似 Reflexion 的内循环框架。强化学习的奖励不是施加在最后的结果上，而是分配（Credit Assignment）到了模型自己纠正自己错误推演的转折点上。这使得 Kimi 在回答刁钻长逻辑题时，表现得极度谨慎。

---

## 4. GLM (智谱 AI)：ALL-Tools 与工具使用的高保真度

**核心哲学**：大模型的核心价值在于链接物理世界（API/系统/软件）；RL 应该围绕着 Action 展开。

### 📌 架构层：GLM 的自回归空白填充优势
*   GLM (General Language Model) 天然带有空白填充（Blank Filling）的预训练目标残留，这使得它在理解复杂的前后文结构、JSON 插入时具有独特优势。
*   从 GLM-130B 的双路 Attention 演进到 GLM-4 后的标准 Causal 结构，其极高的中英文比例词表融合度，也保证了分词切分对于代码符号和中文字符的绝高密度。

### 📌 Agent / RL 层：All Tools 强制约束
*   **工具调用的强化激辩**：传统 RL 让模型说出正确的文本。而 GLM-4 的对齐（RLHF/DPO），核心包含针对 function_call 的树化结构。
*   **多维度奖励塑形 (Reward Shaping)**：如果在 Agentic 任务中，模型调用了天气 API，由于天气查询返回了 Error，模型重试并修好了格式。GLM 的 RL 系统会在“自我修正”和“正确的语法”链路上同时施加正向 Reward。
*   智谱在最近公开的 AutoGLM 和 Z1 技术点中不断强调，基于网页 UI 互动（类似 WebVoyager 操作）的端到端强化学习是未来。这比纯粹做代码推导要引入更多“屏幕坐标生成”和“节点点击”等多模态（Vision-Language-Action）交互的 RL 对齐挑战。

---

## 5. 面试终极总结表格（建议截屏保存备考）

| 独角兽企业 | 核心算力/推理架构突破点 | 强化学习引以为傲的标签 | Agent 落地的首选强项 |
| :--- | :--- | :--- | :--- |
| **DeepSeek** | MLA (极大省显存) + 超细粒度无损 MoE | 高效单体 GRPO、无监督 RL 涌现 (R1-Zero) | 顶级代码 / 高深数理推理 Agent |
| **MiniMax** | Lightning Attention, Linear RNN | 稳定极速异步吞吐 (CISPO) | 超长线多轮次角色扮演 / 情感陪伴 Agent |
| **Kimi**| RoPE 内插扩展、超大 KV 缓存调度网络 | 合成数据闭环、自博弈、中继反思奖赏分配 | 百万字级别研报分析 / 极复杂文档归纳 Agent |
| **GLM**| 空白填充架构余韵、高密度多语言词表 | Function Call 高保真环境建模、网络 GUI 强化 | 手机/电脑自动化实体操控 (AutoGLM)、高阶调用 |
