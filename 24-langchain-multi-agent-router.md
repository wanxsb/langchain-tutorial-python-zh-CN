## 24. 多智能体模式：路由（Router）

> 原文链接: https://docs.langchain.com/oss/python/langchain/multi-agent/router

在 **Router** 架构中，会先有一个“路由步骤”对输入进行分类，然后将其分发给一个或多个专门智能体。这在你有多个**垂直领域（verticals）**——彼此独立的知识域、各自需要单独智能体——时尤其有用。

---

## 关键特性（Key characteristics）

- **Router 负责分解查询**：可以把用户请求拆分成多个子查询；
- **0 个或多个专门智能体可被并行调用**；
- **结果最终被综合为一个统一响应**。

---

## 何时使用（When to use）

在以下场景适合使用 Router 模式：
- 存在多个彼此独立的知识域（每个域需要自己的智能体）；
- 需要并行查询多个来源（如 GitHub / Notion / Slack）；
- 最终希望将多源结果综合为一个统一回答。

---

## 基本实现（Basic implementation）

Router 的职责是：
- 对查询进行分类；
- 将其路由到相应智能体。

可以使用：
- `Command`：路由到**单个**专门智能体；
- `Send`：同时向多个智能体“扇出”（fan-out）并行调用。

### 单智能体路由（Single agent）

使用 `Command` 路由到一个专门智能体：

```python
from langgraph.types import Command


def classify_query(query: str) -> str:
    """使用 LLM 对查询进行分类，确定应该路由到哪个智能体。"""
    # 在此实现分类逻辑
    ...


def route_query(state: State) -> Command:
    """根据分类结果路由到合适的智能体。"""
    active_agent = classify_query(state["query"])

    # 路由到选中的智能体
    return Command(goto=active_agent)
```

### 多智能体并行（Multiple agents, parallel）

使用 `Send` 将查询“扇出”给多个专门智能体并行处理：

```python
from typing import TypedDict
from langgraph.types import Send


class ClassificationResult(TypedDict):
    query: str
    agent: str


def classify_query(query: str) -> list[ClassificationResult]:
    """使用 LLM 对查询进行分类，确定需要调用哪些智能体。"""
    # 在此实现分类逻辑
    ...


def route_query(state: State):
    """根据分类结果路由到相关智能体。"""
    classifications = classify_query(state["query"])

    # 并行扇出到所选智能体
    return [
        Send(c["agent"], {"query": c["query"]})
        for c in classifications
    ]
```

完整实现可参考官方教程：
- **Build a multi-source knowledge base with routing**：
  - 构建一个 Router，同时查询 GitHub / Notion / Slack 等源，并综合结果；
  - 覆盖状态定义、专门智能体、`Send` 并行执行与结果综合等内容。

---

## 无状态 vs. 有状态（Stateless vs. stateful）

Router 有两种使用方式：
- **无状态（Stateless router）**：每个请求独立处理；
- **有状态（Stateful router）**：在多轮对话中维护上下文。

### 无状态（Stateless）

无状态 router 每个请求都**独立路由**，不会记住之前的调用。如果需要多轮对话能力，见下节有状态 router。

> **Router vs. Subagents：**
>
> 二者都可以分发任务给多个智能体，但路由决策方式不同：
> - **Router**：
>   - 由一个专门的“路由步骤”（通常是一次 LLM 调用或规则逻辑）对输入进行分类并派发；
>   - router 本身一般不维护对话历史，也不做多轮编排，只是预处理步骤；
> - **Subagents**：
>   - 由一个“主协调智能体（supervisor）”在多轮对话中动态决定调用哪些子智能体；
>   - 主智能体维护对话上下文，可多轮调用子智能体并执行复杂编排。
>
> 总结：
> - 当你拥有清晰的“输入类别”，并希望某种**确定性 / 轻量级分类**时，使用 **Router**；
> - 当你需要基于不断演化的上下文做灵活编排时，使用 **supervisor + subagents** 模式更合适。

### 有状态（Stateful）

在多轮对话中，你需要在多次调用之间维护上下文。

#### 工具包装法（Tool wrapper）

最简单的方式是：
- 将“无状态 router”包装为一个工具；
- 由一个“带记忆的会话型智能体”来调用 router 工具；
- 记忆与上下文由会话型智能体负责，router 保持无状态。

这样可以：
- 避免在多个并行智能体间自己管理对话历史的复杂性。

```python
@tool
def search_docs(query: str) -> str:
    """在多种文档源中进行搜索。"""
    result = workflow.invoke({"query": query})  # 调用无状态 router workflow
    return result["final_answer"]


# 会话型智能体，把 router 当作一个工具使用
conversational_agent = create_agent(
    model,
    tools=[search_docs],
    prompt="You are a helpful assistant. Use search_docs to answer questions.",
)
```

#### 完整持久化（Full persistence）

如果你希望 router 本身也维护状态，可以：
- 使用持久化机制存储消息历史；
- 在路由到某个智能体时，从 state 中取出历史消息，**选择性地**纳入该智能体的上下文；
- 这也是一种上下文工程的手段。

> 有状态 router 需要你自定义历史管理逻辑：
> - 如果 router 在不同轮次中切换不同智能体，
>   - 对用户来说，对话的“语气 / 角色”可能感觉不连贯；
> - 当同时并行调用多个智能体时，
>   - 你需要在 router 层维护“输入 + 综合输出”的历史，
>   - 再在后续路由逻辑中使用这些历史。
>
> 在许多需要多轮对话的场景中，可以优先考虑 **Handoffs** 或 **Subagents** 模式：
> - 它们在设计上更适合表达“多轮、多状态的对话语义”。

---

*本文档由 LangChain 官方文档翻译而来*
