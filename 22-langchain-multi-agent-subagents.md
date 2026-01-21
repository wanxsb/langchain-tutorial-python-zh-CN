## 22. 多智能体模式：子智能体（Subagents）

> 原文链接: https://docs.langchain.com/oss/python/langchain/multi-agent/subagents

在 **Subagents** 架构中，一个中心的主智能体（通常称为 **supervisor / 协调者**）通过将其他智能体当作“工具”来进行协调：
- 主智能体决定调用哪个子智能体、传入什么输入、以及如何组合子智能体的结果；
- 子智能体本身是**无状态的**——它们不记住过去的交互；
- 所有对话记忆都由主智能体维护；
- 每次子智能体调用都在一个“干净的”上下文窗口中执行，从而避免主对话上下文膨胀（context bloat）。

---

## 关键特性（Key characteristics）

- **集中控制**：所有路由都经过主智能体；
- **不直接与用户交互**：子智能体的结果会返回给主智能体，而不是直接给用户（不过在子智能体内部也可以通过中断（interrupt）与用户交互）；
- **子智能体通过工具暴露**：子智能体以“工具”的形式被调用；
- **支持并行执行**：主智能体在单轮中可以调用多个子智能体。

> **Supervisor vs. Router：**
> - Supervisor（本模式）是一个完整的智能体，会维护对话上下文，并在多轮对话中动态决定要调用哪些子智能体；
> - Router 通常只是一个“单次分类步骤”，只负责把输入分发给某个智能体，而不会维持持续的对话状态。

---

## 何时使用（When to use）

在以下场景适合使用 Subagents 模式：
- 存在多个**清晰不同的领域**（如日历、邮箱、CRM、数据库）；
- 子智能体**不需要**直接与用户对话；
- 你希望在一个中心化的地方把控整个工作流。

若只是少量工具、逻辑较简单，通常一个智能体即可，不必上多智能体模式。

> **子智能体内部需要与用户交互？**
>
> 虽然默认子智能体只把结果返回主智能体，而不直接与用户对话，但你可以在子智能体内部使用“中断（interrupt）”机制来暂停执行、向用户提问或请求审批。此时：
> - 主智能体依然是整体协调者；
> - 子智能体在执行任务中途也可以向用户收集额外信息。

---

## 基本实现（Basic implementation）

核心机制是：**把子智能体包装为一个工具**，供主智能体调用：

```python
from langchain.tools import tool
from langchain.agents import create_agent

# 创建一个子智能体
subagent = create_agent(model="anthropic:claude-sonnet-4-20250514", tools=[...])

# 将子智能体包装为工具
@tool("research", description="Research a topic and return findings")
def call_research_agent(query: str):
    result = subagent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content

# 主智能体，将子智能体工具纳入 tools 列表
main_agent = create_agent(model="anthropic:claude-sonnet-4-20250514", tools=[call_research_agent])
```

---

## 设计决策（Design decisions）

实现 Subagents 模式时，你需要做一些关键设计选择。下表对这些选项做了概览，后续小节会分别展开：

| 决策点                                      | 选项                                       |
| ------------------------------------------- | ------------------------------------------ |
| [**同步 vs. 异步**](#sync-vs-async)         | 同步（阻塞） vs. 异步（后台任务）          |
| [**工具模式**](#tool-patterns)              | 每个子智能体一个工具 vs. 单一调度工具      |
| [**子智能体输入**](#subagent-inputs)        | 仅 query vs. 完整上下文                    |
| [**子智能体输出**](#subagent-outputs)       | 只返回结果 vs. 返回完整对话历史            |

---

## 同步 vs. 异步（Sync vs. async）

子智能体执行可以是：
- **同步（Sync）**：主智能体会等待子智能体完成；
- **异步（Async）**：子智能体在后台运行，主智能体继续与用户交互。

这与 Python 的 `async/await` 概念不同：这里的“异步”指的是在**架构层面**不阻塞主对话。

| 模式      | 主智能体行为                         | 适用场景                                 | 取舍                                   |
| --------- | ------------------------------------ | ---------------------------------------- | -------------------------------------- |
| **Sync**  | 等待子智能体完成                     | 主智能体接下来需要子智能体结果           | 简单直观，但会阻塞对话                 |
| **Async** | 在子智能体后台运行时继续对话         | 子任务独立、用户不必等待任务完成         | 更灵活，但实现更复杂                   |

### 同步（默认）（Synchronous, default）

默认情况下，子智能体调用是同步的：
- 主智能体在每次子调用完成前不会继续下一步；
- 适合：
  - 主智能体需要子结果来生成回复；
  - 任务存在强顺序依赖（如“取数 → 分析 → 回复”）；
  - 子智能体失败时，需要阻止主智能体继续回复。

**权衡：**
- 实现简单，调用即等待结果；
- 用户要等所有子任务完成后才能看到结果；
- 长耗时子任务会“冻结对话”。

### 异步（Asynchronous）

当子任务与主对话相对独立时，可以采用异步执行模式：
- 主智能体只负责启动后台任务，然后可以继续与用户对话；
- 适合：
  - 子任务与当前对话流程关系较弱；
  - 希望用户在后台任务执行时仍能继续聊天；
  - 需要对多个独立任务进行并行处理。

**典型“三工具模式”：**
1. **Start job**：启动后台任务，返回 job ID；
2. **Check status**：根据 job ID 查询状态（pending / running / completed / failed）；
3. **Get result**：在任务完成后拉取结果。

任务完成后，你的应用通常需要向用户发出通知，例如：
- UI 中弹出通知；
- 用户点击后发送一条 `HumanMessage`：`"Check job_123 and summarize the results"`。

---

## 工具模式（Tool patterns）

将子智能体作为工具暴露时，常见有两种方式：

| 模式                                            | 适用场景                                                 | 权衡                                     |
| ----------------------------------------------- | -------------------------------------------------------- | ---------------------------------------- |
| [**每个智能体一个工具**](#tool-per-agent)       | 需要对每个子智能体的输入 / 输出做细粒度控制              | 设置较多，但可高度定制                   |
| [**单一调度工具**](#single-dispatch-tool)       | 智能体数量多、团队分布式开发、偏好“约定优于配置”         | 组合简单，但对每个子智能体的上下文工程控制较弱 |

### 每个智能体一个工具（Tool per agent）

核心思路：**将每个子智能体分别包装为一个工具**，主智能体按需调用：

```python
from langchain.tools import tool
from langchain.agents import create_agent

# 创建一个子智能体
subagent = create_agent(model="...", tools=[...])

# 包装为工具
@tool("subagent_name", description="subagent_description")
def call_subagent(query: str):
    result = subagent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content

# 主智能体，接入该工具
main_agent = create_agent(model="...", tools=[call_subagent])
```

主智能体：
- 判断任务是否匹配子智能体能力；
- 决定何时调用该工具；
- 接收返回结果，继续进行编排。

更高级的上下文控制手法可以配合“Context engineering”一起使用。

### 单一调度工具（Single dispatch tool）

另一种方式：使用**一个参数化工具**来调度多个“短生命周期子智能体”（ephemeral sub-agents）：

- 与“每个子智能体一个工具”不同，这里只定义一个 `task` 工具；
- 通过参数 `agent_name` 指定要调用哪个子智能体；
- 子智能体接收到的内容是一个用户消息（description），最终消息作为工具结果返回。

适用场景：
- 希望多个团队独立开发 / 部署各自的智能体能力；
- 需要把复杂任务放到独立的上下文窗口中执行；
- 希望在不修改协调者代码的情况下新增智能体；
- 更偏好“约定优于配置”的模式。

这种模式牺牲了部分上下文工程的灵活性，但带来了：
- 更简单的组合方式；
- 更强的上下文隔离（每个任务在自己的干净窗口中执行）。

**一个有意思的点：**
- 子智能体的能力可以与主智能体完全相同；
- 此时调用子智能体的主要目的是 **上下文隔离**：
  - 让复杂、多步任务在独立窗口中完成；
  - 最终只返回精简总结，保持主对话历史的干净与高效。

**示例：使用任务调度工具与智能体注册表（Agent registry + task dispatcher）**

```python
from langchain.tools import tool
from langchain.agents import create_agent

# 由不同团队开发的子智能体
research_agent = create_agent(
    model="gpt-4o",
    prompt="You are a research specialist...",
)

writer_agent = create_agent(
    model="gpt-4o",
    prompt="You are a writing specialist...",
)

# 子智能体注册表
SUBAGENTS = {
    "research": research_agent,
    "writer": writer_agent,
}


@tool
def task(
    agent_name: str,
    description: str,
) -> str:
    """为任务启动临时子智能体。

    Available agents:
    - research: Research and fact-finding
    - writer: Content creation and editing
    """
    agent = SUBAGENTS[agent_name]
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": description},
        ]
    })
    return result["messages"][-1].content


# 主协调智能体
main_agent = create_agent(
    model="gpt-4o",
    tools=[task],
    system_prompt=(
        "You coordinate specialized sub-agents. "
        "Available: research (fact-finding), "
        "writer (content creation). "
        "Use the task tool to delegate work."
    ),
)
```

---

## 上下文工程（Context engineering）

Subagents 模式中，需要控制的上下文流主要有三类：

| 类别                                      | 目的                                         | 影响对象                  |
| ----------------------------------------- | -------------------------------------------- | ------------------------- |
| [**Subagent specs**](#subagent-specs)     | 确保在正确场景下调用正确子智能体             | 主智能体的路由决策        |
| [**Subagent inputs**](#subagent-inputs)   | 确保子智能体拿到足够且适当的上下文来执行任务 | 子智能体的执行效果        |
| [**Subagent outputs**](#subagent-outputs) | 确保主智能体能基于子智能体结果做出合理决策   | 主智能体的编排与表现      |

### 子智能体规格（Subagent specs）

子智能体的 **名称（name）** 与 **描述（description）** 是主智能体认知与调用它的主要依据：
- 可以视作**提示工程（prompting levers）**，需要仔细设计；

建议：
- 名称应清晰且偏“动词化”，如：`research_agent`、`code_reviewer`；
- 描述应具体说明：
  - 子智能体负责什么任务；
  - 在什么情况下应当调用它。

对于“单一调度工具”模式：
- 主智能体通过调用 `task` 工具，并传入 `agent_name` 来指定子智能体；
- 可通过以下方式让主智能体了解可用子智能体：
  - 在 system prompt 中**枚举**所有可用智能体；
  - 如果数量较少，可给 `agent_name` 字段加上枚举约束；
  - 如果数量庞大或动态变化，可提供专门的“发现工具”（如 `list_agents` / `search_agents`），供主智能体按需查询。

### 子智能体输入（Subagent inputs）

你可以自定义子智能体接收的上下文，以便其更好地执行任务：
- 除了 `query` 文本，还可以从 state 中拿到：
  - 完整消息历史；
  - 之前的中间结果；
  - 任务相关元数据等。

**示例：从 state 中构建子智能体输入**

```python
from langchain.agents import AgentState
from langchain.tools import tool, ToolRuntime


class CustomState(AgentState):
    example_state_key: str


@tool(
    "subagent1_name",
    description="subagent1_description",
)
def call_subagent1(query: str, runtime: ToolRuntime[None, CustomState]):
    # 根据当前 query 与对话历史构造子智能体输入
    subagent_input = some_logic(query, runtime.state["messages"])
    result = subagent1.invoke({
        "messages": subagent_input,
        # 也可以传递其他 state 字段
        # 需要在主智能体与子智能体的 state schema 中都定义这些键
        "example_state_key": runtime.state["example_state_key"],
    })
    return result["messages"][-1].content
```

### 子智能体输出（Subagent outputs）

同样，你也可以自定义**主智能体接收的内容**，以便更好地使用子智能体结果。

两类常见策略：

1. **通过 prompt 约束子智能体**：
   - 在子智能体的 system prompt 中明确说明：
     - 需要在最终消息中包含哪些关键信息；
     - 主智能体只看到“最终输出”，中间推理与工具调用不会直接可见。

2. **在代码中格式化输出**：
   - 在子智能体工具包装层对返回结果进行处理或增强；
   - 例如通过 `Command` 将特定 state 字段与最终文本一并返回。

**示例：通过 Command 返回结构化结果与 ToolMessage**

```python
from typing import Annotated
from langchain.agents import AgentState
from langchain.tools import InjectedToolCallId
from langgraph.types import Command


@tool(
    "subagent1_name",
    description="subagent1_description",
)
def call_subagent1(
    query: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    result = subagent1.invoke({
        "messages": [{"role": "user", "content": query}],
    })
    return Command(update={
        # 从子智能体返回并写入主智能体 state
        "example_state_key": result["example_state_key"],
        "messages": [
            ToolMessage(
                content=result["messages"][-1].content,
                tool_call_id=tool_call_id,
            ),
        ],
    })
```

---

*本文档由 LangChain 官方文档翻译而来*
