## 18. 智能体中的上下文工程（Context engineering in agents）

> 原文链接: https://docs.langchain.com/oss/python/langchain/context-engineering

## 概述（Overview）

构建智能体（或任何 LLM 应用）最难的部分，是让它“足够可靠”。很多原型在 demo 时看起来可用，但在真实场景中经常失败。

### 为什么智能体会失败？（Why do agents fail?）

当智能体失败时，通常是因为智能体内部的 LLM 调用了“错误的动作”，或者没有按预期做事。LLM 失败大致有两种原因：

1. 底层 LLM 本身能力不够
2. 没有向 LLM 传递“正确的上下文”

更多时候，真正的原因其实是 **第二种**：上下文不对。

**上下文工程（Context engineering）** 的核心，是以正确的格式把“正确的信息与工具”交给 LLM，让它能够完成任务。这是 AI 工程师的首要工作。缺少“正确上下文”是阻碍智能体可靠性的首要因素，而 LangChain 的智能体抽象正是为上下文工程而设计的。

如果你刚接触上下文工程，推荐先阅读“上下文类型的概念性概览”，理解各种上下文类型以及何时使用。

---

## 智能体循环（The agent loop）

一个典型的智能体循环包含两个主要步骤：

1. **模型调用（Model call）**：
   - 使用 prompt 和可用工具调用 LLM；
   - 返回“直接响应”或“工具调用请求”。
2. **工具执行（Tool execution）**：
   - 执行 LLM 请求的工具；
   - 返回工具结果。

这个循环会持续，直到 LLM 决定“结束”。

---

## 你能控制什么（What you can control）

要构建可靠的智能体，你需要控制：
- **每一步模型调用时发生什么**；
- **在这些步骤之间发生什么**。

可以从三种“上下文类型”来理解：

| 上下文类型                                      | 你能控制的内容                                                                     | 短暂 / 持久             |
| --------------------------------------------- | ---------------------------------------------------------------------------------- | ----------------------- |
| **模型上下文（Model Context）**               | 每次模型调用时传入的内容（指令、消息历史、工具、响应格式）                        | 短暂（per-call）        |
| **工具上下文（Tool Context）**                | 工具可以访问 / 读写的内容（state、store、runtime context）                        | 持久                    |
| **生命周期上下文（Life-cycle Context）**      | 模型与工具调用之间发生的事（摘要、防护栏、日志等）                                 | 持久                    |

- **短暂上下文（Transient context）**：
  - 单次 LLM 调用能看到的所有内容；
  - 可以修改消息、工具或 prompt，而不改变持久 state。

- **持久上下文（Persistent context）**：
  - 在多轮对话中保存在 state / store 里的内容；
  - 生命周期钩子和工具写入会永久修改它。

---

## 数据源（Data sources）

在整个过程中，智能体会读写不同的数据源：

| 数据源               | 别名                   | 作用域              | 示例                                                                 |
| -------------------- | ---------------------- | ------------------- | -------------------------------------------------------------------- |
| **Runtime Context**  | 静态配置               | 会话级（per thread）| 用户 ID、API Key、数据库连接、权限、环境配置等                       |
| **State**            | 短期记忆               | 会话级              | 当前消息、上传文件、认证状态、工具结果等                             |
| **Store**            | 长期记忆               | 跨会话              | 用户偏好、提炼出的洞见、记忆、历史数据等                             |

LangChain 的 **中间件（Middleware）** 是上下文工程的底层机制。通过中间件，你可以在智能体生命周期的任意步骤：
- 更新上下文（update context）；
- 跳转到其他步骤（jump in lifecycle）。

下面分模块介绍：
- 模型上下文（Model context）
- 工具上下文（Tool context）
- 生命周期上下文（Life-cycle context）

---

## 模型上下文（Model context）

模型上下文决定了每次模型调用时传入的内容：
- System Prompt（系统提示）
- Messages（消息列表 / 对话历史）
- Tools（可用工具）
- Model（使用哪个模型及其配置）
- Response Format（期望的输出格式）

这些内容都可以来自：
- **State（短期记忆）**
- **Store（长期记忆）**
- **Runtime Context（运行时上下文）**

### System Prompt（系统提示）

系统提示用于设定 LLM 的行为与能力。不同用户、上下文或对话阶段，往往需要不同的指令。成功的智能体会基于记忆、偏好和配置，为当前会话状态提供“正确”的系统提示。

#### 从 State 读取（基于消息数量调整）

```python
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest


@dynamic_prompt
def state_aware_prompt(request: ModelRequest) -> str:
    # request.messages 是 request.state["messages"] 的便捷访问方式
    message_count = len(request.messages)

    base = "You are a helpful assistant."

    if message_count > 10:
        base += "\nThis is a long conversation - be extra concise."

    return base


agent = create_agent(
    model="gpt-4o",
    tools=[...],
    middleware=[state_aware_prompt],
)
```

#### 从 Store 读取（基于长期偏好调整）

```python
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langgraph.store.memory import InMemoryStore


@dataclass
class Context:
    user_id: str


@dynamic_prompt
def store_aware_prompt(request: ModelRequest) -> str:
    """根据长期记忆中的用户偏好调整系统提示。"""
    user_id = request.runtime.context.user_id

    # 从 Store 中读取用户偏好
    store = request.runtime.store
    user_prefs = store.get(("preferences",), user_id)

    base = "You are a helpful assistant."

    if user_prefs:
        style = user_prefs.value.get("communication_style", "balanced")
        base += f"\nUser prefers {style} responses."

    return base


agent = create_agent(
    model="gpt-4o",
    tools=[...],
    middleware=[store_aware_prompt],
    context_schema=Context,
    store=InMemoryStore(),
)
```

#### 从 Runtime Context 读取（基于角色和环境调整）

```python
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest


@dataclass
class Context:
    user_role: str
    deployment_env: str


@dynamic_prompt
def context_aware_prompt(request: ModelRequest) -> str:
    """根据运行时上下文（角色、环境）调整系统提示。"""
    user_role = request.runtime.context.user_role
    env = request.runtime.context.deployment_env

    base = "You are a helpful assistant."

    if user_role == "admin":
        base += "\nYou have admin access. You can perform all operations."
    elif user_role == "viewer":
        base += "\nYou have read-only access. Guide users to read operations only."

    if env == "production":
        base += "\nBe extra careful with any data modifications."

    return base


agent = create_agent(
    model="gpt-4o",
    tools=[...],
    middleware=[context_aware_prompt],
    context_schema=Context,
)
```

### Messages（消息）

消息构成了传给 LLM 的完整 prompt。管理好消息内容对 LLM 输出质量至关重要：
- 需要包含足够的上下文以生成高质量回答；
- 又不能过长导致成本与延迟过高或上下文上限问题。

常用手段包括：
- 基于 **State** 做消息裁剪 / 过滤；
- 从 **Store** 中注入额外信息（如历史关键摘要）；
- 基于 **Runtime Context** 动态控制哪些消息应被包含。

（具体实现可参考“短期记忆（Short-term memory）”和“SummarizationMiddleware”文档。）

### Tools（工具）

工具是智能体可以用来“采取行动”的接口。上下文工程中的关键问题包括：
- **定义工具（Defining tools）**：提供合适的 docstring、参数名与类型；
- **选择工具（Selecting tools）**：在不同上下文下动态裁剪可见工具集合。

你可以使用：
- 静态工具列表（简单场景）；
- LLM 辅助的工具选择中间件（如 LLMToolSelectorMiddleware）；
- 自定义中间件（如前文的 `select_tools` 示例）。

### Model（模型）

模型本身也是上下文工程的一部分：
- 选择哪个 provider / 模型系列；
- 使用何种温度、max_tokens 等参数；
- 甚至在运行时基于上下文动态切换模型（如 `DynamicModelMiddleware`）。

### Response Format（响应格式）

响应格式决定了模型最终输出的 schema：
- 自然语言；
- 结构化 JSON；
- Pydantic / dataclass 对象等。

你可以在 `create_agent` 时通过 `response_format` 配置：
- `ProviderStrategy` / `ToolStrategy`；
- 或直接传入 schema 类型，由 LangChain 自动选择策略。

---

## 工具上下文（Tool context）

工具既会 **读取** 上下文，也会 **写入** 上下文。

- 在最简单的情况下：
  - 工具接收 LLM 的参数；
  - 执行操作并返回 ToolMessage；
- 在更复杂的情况下：
  - 工具会从 state / store / runtime context 读取额外信息；
  - 并将重要信息写回 state / store，以供后续步骤使用。

### Reads（读取）

多数真实环境中的工具需要：
- 用户 ID（查询数据库）；
- API Key（访问外部服务）；
- 当前会话状态（决定是否继续执行）。

工具可以从：
- **State** 读取当前会话信息；
- **Store** 读取长期偏好 / 历史数据；
- **Runtime Context** 读取配置（如 API key、DB 连接串等）。

#### 从 State 读取会话信息

```python
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent


@tool
def check_authentication(
    runtime: ToolRuntime,
) -> str:
    """检查用户是否已通过认证。"""
    # 从 State 读取当前认证状态
    current_state = runtime.state
    is_authenticated = current_state.get("authenticated", False)

    if is_authenticated:
        return "User is authenticated"
    else:
        return "User is not authenticated"


agent = create_agent(
    model="gpt-4o",
    tools=[check_authentication],
)
```

#### 从 Store 读取用户偏好

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore


@dataclass
class Context:
    user_id: str


@tool
def get_preference(
    preference_key: str,
    runtime: ToolRuntime[Context],
) -> str:
    """从 Store 中获取用户偏好。"""
    user_id = runtime.context.user_id

    store = runtime.store
    existing_prefs = store.get(("preferences",), user_id)

    if existing_prefs:
        value = existing_prefs.value.get(preference_key)
        return f"{preference_key}: {value}" if value else f"No preference set for {preference_key}"
    else:
        return "No preferences found"


agent = create_agent(
    model="gpt-4o",
    tools=[get_preference],
    context_schema=Context,
    store=InMemoryStore(),
)
```

#### 从 Runtime Context 读取配置

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent


@dataclass
class Context:
    user_id: str
    api_key: str
    db_connection: str


@tool
def fetch_user_data(
    query: str,
    runtime: ToolRuntime[Context],
) -> str:
    """使用运行时配置获取数据。"""
    user_id = runtime.context.user_id
    api_key = runtime.context.api_key
    db_connection = runtime.context.db_connection

    # 使用配置执行查询（伪代码）
    results = perform_database_query(db_connection, query, api_key)

    return f"Found {len(results)} results for user {user_id}"


agent = create_agent(
    model="gpt-4o",
    tools=[fetch_user_data],
    context_schema=Context,
)

# 调用时注入运行时上下文
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Get my data"}]},
    context=Context(
        user_id="user_123",
        api_key="sk-...",
        db_connection="postgresql://...",
    ),
)
```

### Writes（写入）

工具结果不仅可以直接返回给模型，还可以用于：
- 更新 state（会话内信息）；
- 更新 store（跨会话长期信息）。

#### 写入 State：使用 Command 更新会话状态

```python
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langgraph.types import Command


@tool
def authenticate_user(
    password: str,
    runtime: ToolRuntime,
) -> Command:
    """验证用户并更新 State。"""
    # 这里用简单逻辑演示
    if password == "correct":
        # 写入 State：标记为已认证
        return Command(update={"authenticated": True})
    else:
        return Command(update={"authenticated": False})


agent = create_agent(
    model="gpt-4o",
    tools=[authenticate_user],
)
```

#### 写入 Store：跨会话持久化数据

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.agents import create_agent
from langgraph.store.memory import InMemoryStore


@dataclass
class Context:
    user_id: str


@tool
def save_preference(
    preference_key: str,
    preference_value: str,
    runtime: ToolRuntime[Context],
) -> str:
    """将用户偏好存入 Store。"""
    user_id = runtime.context.user_id

    store = runtime.store
    existing_prefs = store.get(("preferences",), user_id)

    # 合并已有偏好
    prefs = existing_prefs.value if existing_prefs else {}
    prefs[preference_key] = preference_value

    # 写入 Store：保存更新后的偏好
    store.put(("preferences",), user_id, prefs)

    return f"Saved preference: {preference_key} = {preference_value}"


agent = create_agent(
    model="gpt-4o",
    tools=[save_preference],
    context_schema=Context,
    store=InMemoryStore(),
)
```

更多关于在工具中访问 state、store 和 runtime context 的示例，可参考 **Tools** 文档。

---

## 生命周期上下文（Life-cycle context）

生命周期上下文控制在“核心智能体步骤之间”发生的事情，例如：
- 对话摘要
- 防护栏
- 日志 / 监控

如前文所述，中间件是实现生命周期上下文的关键机制。通过中间件，你可以：

1. **更新上下文（Update context）**：
   - 修改 state / store；
   - 更新消息历史；
   - 保存洞见或统计信息。
2. **跳转生命周期（Jump in the lifecycle）**：
   - 根据上下文跳转到不同步骤（例如：
     - 某条件满足时跳过工具执行；
     - 使用修改后的上下文重新调用模型）。

### 示例：摘要（Summarization）

最常见的生命周期模式之一，是在对话过长时自动压缩历史。与“仅对本次调用的消息做裁剪”的短暂处理不同，**摘要会持久更新 state**：
- 用摘要永久替换旧消息；
- 让后续轮次只看到压缩后的历史。

LangChain 提供了内置的 `SummarizationMiddleware`：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    model="gpt-4o",
    tools=[...],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",
            trigger={"tokens": 4000},    # tokens 超过 4000 时触发
            keep={"messages": 20},       # 保留最近 20 条消息
        ),
    ],
)
```

当对话超过 token 限制时，`SummarizationMiddleware` 会自动进行：
1. 使用一个单独的 LLM 调用对较早的消息做摘要；
2. 在 `State` 中用“摘要消息”替换原有旧消息（**永久**）；
3. 最近的消息保持原样以维持上下文。

---

## 最佳实践（Best practices）

1. **从简单开始**：
   - 先用静态 prompt 和固定工具集；
   - 确认原型可靠后再逐步增加动态上下文工程逻辑。

2. **增量式测试**：
   - 每次只引入一个新的上下文工程特性；
   - 对比前后效果并记录。

3. **监控性能**：
   - 监控模型调用次数、token 用量和延迟；
   - 使用 LangSmith 等工具做可观测性分析。

4. **优先复用内置中间件**：
   - 如 `SummarizationMiddleware`、工具选择中间件等；
   - 在此基础上再扩展自定义逻辑。

5. **清晰记录上下文策略**：
   - 文档化“当前传给模型的上下文有哪些、为什么这样设计”；
   - 方便团队协作与后续维护。

6. **区分短暂与持久上下文**：
   - 模型上下文的改变是“短暂”的（只影响当前调用）；
   - 生命周期上下文的改变会持久写入 state / store。

---

## 相关资源（Related resources）

- **Context conceptual overview** — 上下文类型与使用场景的概念性概览
- **Middleware** — 中间件完整指南
- **Tools** — 工具创建与上下文访问
- **Memory** — 短期与长期记忆模式
- **Agents** — 智能体核心概念

---

*本文档由 LangChain 官方文档翻译而来*
