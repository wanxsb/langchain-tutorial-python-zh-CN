## 21. 多智能体（Multi-agent）

> 原文链接: https://docs.langchain.com/oss/python/langchain/multi-agent/index

多智能体系统通过协调多个“专长组件”来处理复杂工作流。但并不是所有复杂任务都需要多智能体——**一个配置合理（有时是动态工具 + 精心设计 prompt）的单智能体**，往往也能达到类似效果。

---

## 为什么需要多智能体？（Why multi-agent?）

当开发者说“需要多智能体”时，通常是在追求以下一种或多种能力：

- **上下文管理（Context management）**：
  - 在不“撑爆”模型上下文窗口的前提下提供专业知识；
  - 如果上下文无限大且延迟为 0，那么可以直接把所有知识都塞进一个 prompt；
  - 现实中做不到，因此需要模式化的方式，按需暴露相关信息。

- **分布式开发（Distributed development）**：
  - 允许不同团队独立开发与维护各自的能力模块；
  - 再将它们组合成一个边界清晰的大系统。

- **并行化（Parallelization）**：
  - 为子任务启动“专门工人”，并发执行以更快得到结果。

多智能体模式在以下场景特别有价值：

- 单一智能体拥有**过多工具**，导致工具选择不佳；
- 任务需要专业知识和大量上下文（长 prompt + 领域特定工具）；
- 需要强约束的顺序流程，某些能力只有在满足条件后才被“解锁”。

多智能体设计的核心始终是 **上下文工程（context engineering）**——决定**每个智能体能看到什么信息**。系统质量取决于：
- 是否保证每个智能体只获取完成其任务所需的“正确数据”。

---

## 模式（Patterns）

构建多智能体系统时，常用的模式主要有以下几种，各自适用不同场景：

| 模式                                                                    | 工作方式说明                                                                                                                              |
| ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| [**Subagents**](/oss/python/langchain/multi-agent/subagents)           | 主智能体作为协调者，将子智能体当作“工具”调用。所有路由都通过主智能体，由它决定何时、如何调用各个子智能体。                            |
| [**Handoffs**](/oss/python/langchain/multi-agent/handoffs)             | 行为会根据状态动态变化。工具调用可以更新状态变量，从而触发路由或配置变化，切换智能体或调整当前智能体的工具 / prompt。              |
| [**Skills**](/oss/python/langchain/multi-agent/skills)                 | 按需加载“技能”：专门的 prompt 与知识。始终只有“一个智能体”在控制全局，只是根据需要加载不同技能作为上下文。                         |
| [**Router**](/oss/python/langchain/multi-agent/router)                 | 先有一个“路由步骤”，对输入做分类，再将其分发给一个或多个专门智能体。结果最后被汇总成一个综合响应。                                   |
| [**Custom workflow**](/oss/python/langchain/multi-agent/custom-workflow) | 使用 [LangGraph](/oss/python/langgraph/overview) 构建自定义执行流，将确定性逻辑和智能体行为混合在一起；可以将其他模式嵌为节点。        |

### 如何选择模式（Choosing a pattern）

下面的表格可以帮你根据需求选模式：

| 模式                                                          | 分布式开发 | 并行化 | 多跳调用 | 直接与用户交互 |
| ------------------------------------------------------------- | ---------- | ------ | -------- | -------------- |
| [**Subagents**](/oss/python/langchain/multi-agent/subagents)  | ⭐⭐⭐⭐⭐      | ⭐⭐⭐⭐⭐  | ⭐⭐⭐⭐⭐   | ⭐              |
| [**Handoffs**](/oss/python/langchain/multi-agent/handoffs)    | —          | —      | ⭐⭐⭐⭐⭐   | ⭐⭐⭐⭐⭐          |
| [**Skills**](/oss/python/langchain/multi-agent/skills)        | ⭐⭐⭐⭐⭐      | ⭐⭐⭐    | ⭐⭐⭐⭐⭐   | ⭐⭐⭐⭐⭐          |
| [**Router**](/oss/python/langchain/multi-agent/router)        | ⭐⭐⭐        | ⭐⭐⭐⭐⭐  | —        | ⭐⭐⭐            |

- **分布式开发**：不同团队是否能独立维护各组件？
- **并行化**：是否支持多个智能体并发执行？
- **多跳调用（Multi-hop）**：是否支持串联调用多个子智能体？
- **直接与用户交互**：子智能体是否能直接与用户对话？

> 可以混用模式！
>
> 例如：
> - 一个 **subagents** 架构中的工具，可以再调用自定义 workflow 或 router 智能体；
> - 子智能体自身也可以使用 **skills** 模式按需加载上下文。
>
> 组合空间非常灵活。

---

## 可视化概览（Visual overview）

### Subagents

- 主智能体协调子智能体，并将它们当作工具调用；
- 所有路由都经过主智能体。

> Subagents 模式：主智能体协调若干子智能体作为工具。

### Handoffs

- 智能体之间通过工具调用“移交控制权”；
- 每个智能体可以：
  - 把控制权交给其他智能体，
  - 或直接给用户回复。

> Handoffs 模式：智能体之间通过工具调用进行控制权交接。

### Skills

- 始终只有一个“控制智能体”；
- 它会在需要时加载专门的 prompt / 文档 / 能力作为“技能”，并纳入上下文；
- 不需要多个智能体实体。

> Skills 模式：单智能体按需加载专门上下文。

### Router

- 先经过“路由步骤”对输入进行分类；
- 再将输入分发给一个或多个专门智能体；
- 最后将结果综合为一个统一响应。

> Router 模式：路由步骤负责把输入分发给专门智能体。

---

## 性能对比（Performance comparison）

不同模式在性能上的表现不同。理解这些差异有助于根据延迟与成本要求选择合适的模式。

**关键指标：**
- **Model calls**：LLM 调用次数。
  - 调用越多 → 延迟越高（尤其是串行调用时）→ API 成本越高；
- **Tokens processed**：所有调用中处理的 token 总数。
  - tokens 越多 → 成本越高，越容易触发上下文上限。

### 单次请求（One-shot request）

> **用户：**“Buy coffee”

一个专门的“咖啡智能体 / 技能”可以调用 `buy_coffee` 工具。

| 模式                                                          | 模型调用数 | 最佳选择 |
| ------------------------------------------------------------- | ---------- | -------- |
| [**Subagents**](/oss/python/langchain/multi-agent/subagents)  | 4          |          |
| [**Handoffs**](/oss/python/langchain/multi-agent/handoffs)    | 3          | ✅        |
| [**Skills**](/oss/python/langchain/multi-agent/skills)        | 3          | ✅        |
| [**Router**](/oss/python/langchain/multi-agent/router)        | 3          | ✅        |

**要点：**
- Handoffs / Skills / Router：单任务时都只需 **3 次调用**；
- Subagents：多 1 次调用，因为结果要回流到主智能体做统一协调；
  - 这增加了开销，但也提供了更强的集中控制能力。

### 重复请求（Repeat request）

> **第 1 轮：**“Buy coffee”  
> **第 2 轮：**“Buy coffee again”

用户在同一个对话里重复相同请求。

| 模式                                                          | 第 2 轮调用数 | 总调用数（两轮） | 最佳选择 |
| ------------------------------------------------------------- | ------------- | ---------------- | -------- |
| [**Subagents**](/oss/python/langchain/multi-agent/subagents)  | 4             | 8                |          |
| [**Handoffs**](/oss/python/langchain/multi-agent/handoffs)    | 2             | 5                | ✅        |
| [**Skills**](/oss/python/langchain/multi-agent/skills)        | 2             | 5                | ✅        |
| [**Router**](/oss/python/langchain/multi-agent/router)        | 3             | 6                |          |

**直观理解：**

- **Subagents（8 调用）**：
  - 设计上是“无状态”的：每次调用都走完整流程；
  - 主智能体保持对话上下文，但子智能体每次从头开始；
  - 提供了很强的上下文隔离，但会重复消耗调用次数。

- **Handoffs（5 调用）**：
  - 第 1 轮完成后，“咖啡智能体”的状态仍然存在；
  - 第 2 轮不再需要 handoff，直接调用 `buy_coffee` 工具 + 回复用户 → 2 次调用；
  - 相比每轮都走完整流程，节省了大约 40% 的调用。

- **Skills（5 调用）**：
  - 第 1 轮中已加载过 coffee skill 的上下文；
  - 第 2 轮直接复用已加载的 skill，上下文仍在对话中；
  - 与 Handoffs 类似，也节省了调用次数。

- **Router（6 调用）**：
  - Router 自身是“无状态”的，每次请求都需 LLM 做一次路由；
  - 可通过在上层再包一层 stateful agent 来优化。

### 多领域任务（Multi-domain）

> **用户：**“Compare Python, JavaScript, and Rust for web development”

每种语言智能体 / 技能都带有约 2000 tokens 的文档。假设所有模式都可以并行调用工具。

| 模式                                                          | 调用数 | 总 tokens | 最佳选择 |
| ------------------------------------------------------------- | ------ | --------- | -------- |
| [**Subagents**](/oss/python/langchain/multi-agent/subagents)  | 5      | ~9K       | ✅        |
| [**Handoffs**](/oss/python/langchain/multi-agent/handoffs)    | 7+     | ~14K+     |          |
| [**Skills**](/oss/python/langchain/multi-agent/skills)        | 3      | ~15K      |          |
| [**Router**](/oss/python/langchain/multi-agent/router)        | 5      | ~9K       | ✅        |

**简要对比：**

- **Subagents（5 调用，~9K tokens）**：
  - 每个子智能体在**自己的上下文中独立工作**；
  - 只加载与该子任务相关的文档；
  - 总 token 使用量较低。

- **Handoffs（7+ 调用，~14K+ tokens）**：
  - 执行是**串行的**，无法并行查询三种语言；
  - 随着对话历史增长，token 消耗也增加。

- **Skills（3 调用，~15K tokens）**：
  - 调用次数少，但上下文会不断“累积”：
    - 一旦加载了 3 个技能，对后续每次调用都要处理所有 6K tokens 文档；
  - 总 token 使用反而更高。

- **Router（5 调用，~9K tokens）**：
  - 通过 LLM 路由，再并行调用各领域智能体；
  - token 使用与 Subagents 类似，但多了显式路由步骤。

**关键结论：**

- 多领域任务更适合能并行执行的模式（Subagents、Router）；
- Skills 调用次数少，但因上下文累计导致 token 成本偏高；
- Handoffs 在这里相对低效：不能并行，只能顺序调用。

---

## 总结（Summary）

三种场景下各模式的整体对比：

| 模式                                                          | 单次请求 | 重复请求总调用 | 多领域场景                |
| ------------------------------------------------------------- | -------- | -------------- | ------------------------- |
| [**Subagents**](/oss/python/langchain/multi-agent/subagents)  | 4 调用   | 8 调用（4+4）  | 5 调用，约 9K tokens      |
| [**Handoffs**](/oss/python/langchain/multi-agent/handoffs)    | 3 调用   | 5 调用（3+2）  | 7+ 调用，约 14K+ tokens   |
| [**Skills**](/oss/python/langchain/multi-agent/skills)        | 3 调用   | 5 调用（3+2）  | 3 调用，约 15K tokens     |
| [**Router**](/oss/python/langchain/multi-agent/router)        | 3 调用   | 6 调用（3+3）  | 5 调用，约 9K tokens      |

### 如何按目标选择模式（Choosing a pattern）

| 优化目标                 | Subagents                                           | Handoffs                                             | Skills                                               | Router                                               |
| ------------------------ | --------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------- |
| 单次请求                 | ✅                                                   | ✅                                                    | ✅                                                    |                                                      |
| 重复请求                 | ✅（成本稳定、强隔离）                              | ✅（充分复用已有上下文）                              |                                                      |                                                      |
| 并行执行                 | ✅                                                   | ✅（在某些设计下可混用）                              |                                                      | ✅                                                    |
| 大上下文领域             | ✅（上下文隔离，每个子智能体只看相关内容）          | ✅                                                    |                                                      | ✅                                                    |
| 简单且聚焦的任务         | ✅                                                   |                                                      |                                                      |                                                      |

> 实战建议：
>
> - 如果你一开始不确定是否需要多智能体，先从**单智能体 + 良好上下文工程**开始；
> - 当出现工具太多、领域太多、需要并行或强隔离时，再逐步引入相应的多智能体模式；
> - 混合使用 Subagents / Handoffs / Skills / Router 往往能在灵活性、成本和可维护性之间取得最好平衡。

---

*本文档由 LangChain 官方文档翻译而来*
