## 6. Agents（智能体）

> 原文链接: https://docs.langchain.com/oss/python/langchain/agents

Agents 将语言模型和工具（Tools）结合起来，用来创建可以 **推理目标、选择并调用工具、迭代执行直至完成任务** 的系统。`create_agent` 提供了一个可用于生产环境的智能体实现。

一个智能体会反复循环，直到满足停止条件——要么模型给出最终输出，要么达到设定的迭代次数上限。

在 LangChain 中，`create_agent` 会基于 LangGraph 构建一个 **图（graph）形式的智能体运行时**。图由节点（步骤）和边（连接）组成，用于定义智能体如何处理信息。智能体会执行图中的不同节点，例如：

- 调用模型的 **模型节点**
- 执行某个工具的 **工具节点**
- 做前后处理或控制流的 **中间件节点**

---

## 核心组件

智能体由三部分核心组件组成：

- **模型（Model）**：负责理解、推理与生成。
- **工具（Tools）**：执行外部动作，如调用 API、查询数据库、检索文档等。
- **中间件（Middleware）与内存（Memory）**：扩展行为、控制流程、持久化状态。

下面分别介绍。

---

## 模型（Model）

LangChain 支持多种方式配置模型，包括 **静态模型** 与 **动态模型**。

### 静态模型（Static model）

静态模型在创建智能体时就配置好，并在执行期间保持不变。这是最常见也是最直接的用法。

你可以直接传入一个模型标识符字符串，`create_agent` 会自动为你初始化模型：

```python
from langchain.agents import create_agent

# 使用模型标识符字符串创建智能体
agent = create_agent("openai:gpt-5", tools=tools)
```

对于常见 provider，模型前缀可以被自动推断，例如：

- `"gpt-5"` 会被推断为 `"openai:gpt-5"`

如果你需要对模型的配置（如温度、超时时间、最大 token 数等）做更精细控制，可以先通过对应 provider 包初始化模型实例，然后将这个实例传给 `create_agent`：

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

# 配置更细致的模型参数
model = ChatOpenAI(
    model="gpt-4o",
    temperature=0.2,
    max_tokens=512,
    timeout=10,
)

agent = create_agent(
    model=model,
    tools=tools,
)
```

### 动态模型（Dynamic model）

动态模型指的是：**在运行时根据当前状态或上下文选择不同的模型**。这对实现复杂路由逻辑、成本优化或能力分级非常有用。

要使用动态模型，可以通过中间件来“包裹”模型调用。例如，根据对话长度选择不同的模型：

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse

basic_model = ChatOpenAI(model="gpt-4o-mini")
advanced_model = ChatOpenAI(model="gpt-4o")

@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    """根据对话消息数量选择不同模型。"""
    message_count = len(request.state["messages"])

    if message_count > 10:
        # 对话较长时使用更强的模型
        model = advanced_model
    else:
        # 默认使用轻量模型以节省成本
        model = basic_model

    # 使用覆盖后的模型继续处理请求
    return handler(request.override(model=model))


agent = create_agent(
    model=basic_model,               # 默认模型
    tools=tools,
    middleware=[dynamic_model_selection],
)
```

> 如果你使用 **结构化输出（structured output）**，并且需要动态模型选择，务必确保通过中间件传入的模型不是已经与工具强绑定的模型，否则可能影响工具调用和输出格式。

---

## 工具（Tools）

工具是智能体与外部世界交互的接口，让模型可以“执行动作”，而不仅是“生成文本”。

与简单地在模型上绑定工具相比，智能体在工具调用方面提供了更多能力：

- 能按需要调用 **多个工具** 并串联它们
- 能在合适的情况下 **并行调用工具**
- 能基于前一步的结果 **动态决定下一个工具**
- 提供工具调用的 **重试与错误处理逻辑**
- 在多次工具调用之间 **保持状态持久性**

### 定义工具

你可以将普通的 Python 函数或协程封装为工具。使用 `@tool` 装饰器可以自定义工具的名称、描述和参数模式等属性。

```python
from langchain.tools import tool
from langchain.agents import create_agent

@tool
def search(query: str) -> str:
    """搜索信息。"""
    return f"Results for: {query}"

@tool
def get_weather(location: str) -> str:
    """获取指定地点的天气信息。"""
    return f"Weather in {location}: Sunny, 72°F"


agent = create_agent(
    model,
    tools=[search, get_weather],
)
```

> 工具的名称、文档字符串（docstring）和参数名称都会出现在模型提示中，因此尽量写得 **清晰具体**。

如果你传入一个空的工具列表，智能体就只包含一个 LLM 节点，不具备工具调用能力。

### 工具错误处理

你可以使用中间件来统一处理工具执行过程中出现的错误。通过 `@wrap_tool_call` 装饰器可以拦截每次工具调用，并自定义错误返回：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage

@wrap_tool_call
def handle_tool_errors(request, handler):
    """自定义工具错误处理逻辑。"""
    try:
        return handler(request)
    except Exception as e:
        # 将错误信息包装为 ToolMessage 返回给模型
        return ToolMessage(
            content=f"Tool error: 请检查输入参数并重试。（{str(e)}）",
            tool_call_id=request.tool_call["id"],
        )


agent = create_agent(
    model="gpt-4o",
    tools=[search, get_weather],
    middleware=[handle_tool_errors],
)
```

当工具执行失败时，智能体会收到一个包含错误描述的 `ToolMessage`，模型可以据此决定下一步（例如提示用户修正输入、尝试其他工具等）。

---

## 系统提示（System prompt）

你可以通过 `system_prompt` 参数来控制智能体的“角色”和“行为风格”，它可以是一个简单字符串，也可以是一个 `SystemMessage`。

```python
from langchain.agents import create_agent

agent = create_agent(
    model,
    tools,
    system_prompt="You are a helpful assistant. Be concise and accurate.",  # 你是一个乐于助人且简洁、准确的助手
)
```

当没有显式提供 `system_prompt` 时，智能体会仅根据对话消息来推断任务。  
对于某些 provider（例如 Anthropic），使用 `SystemMessage` 可以更精细地控制提示结构（如启用缓存、分块内容等）。

---

## 动态系统提示（Dynamic system prompt）

有时你需要 **根据运行时上下文或智能体状态动态调整系统提示**，比如：

- 根据用户级别（新手 / 专家）给出不同详尽程度的回答
- 根据业务场景切换不同的助手机器人 persona

这可以通过中间件装饰器 `@dynamic_prompt` 实现：

```python
from typing import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest


class Context(TypedDict):
    """上下文结构定义。"""
    user_role: str  # 用户角色，比如 "expert" 或 "beginner"


@dynamic_prompt
def user_role_prompt(request: ModelRequest) -> str:
    """根据用户角色动态生成系统提示。"""
    user_role = request.runtime.context.get("user_role", "user")
    base_prompt = "You are a helpful assistant."

    if user_role == "expert":
        return f"{base_prompt} Provide detailed technical responses."
    elif user_role == "beginner":
        return f"{base_prompt} Explain concepts simply and avoid jargon."

    return base_prompt


agent = create_agent(
    model="gpt-4o",
    tools=[search],
    middleware=[user_role_prompt],
    context_schema=Context,
)

# 系统提示会根据 context 中的 user_role 字段进行动态设置
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Explain machine learning"}]},
    context={"user_role": "expert"},
)
```

---

## Structured Output（结构化输出）

在许多应用中，希望智能体返回 **结构化数据**（例如 JSON / 对象），而不是自由文本。LangChain 为此提供了两种策略：

- `ToolStrategy`：通过“工具”来实现结构化输出，适用于 provider 不支持原生结构化输出或行为不够稳定的情况。
- `ProviderStrategy`：利用 provider 自身的原生结构化输出能力。

示例（使用 `ToolStrategy` 将结构化响应描述为一个 schema）：

```python
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


@dataclass
class ContactInfo:
    """联系人信息结构。"""
    name: str
    email: str | None = None
    phone: str | None = None


agent = create_agent(
    model="gpt-4o",
    tools=tools,
    response_format=ToolStrategy(ContactInfo),
)
```

> 自 `langchain 1.0` 起，不再支持仅传入 schema（例如 `response_format=ContactInfo`）的简写写法，必须显式使用 `ToolStrategy` 或 `ProviderStrategy`。

---

## 内存（Memory）

智能体会自动通过 **消息状态** 维护对话历史，这本身就提供了一种“短期记忆”。  
除此之外，你还可以配置自定义状态结构，以在对话中存储额外信息。

自定义状态 schema 推荐使用 `TypedDict` 来定义。例如：

```python
from typing import TypedDict


class AgentState(TypedDict):
    """智能体自定义状态结构。"""
    messages: list
    # 比如累计消耗的 token 数
    total_tokens: int
```

> 在 `langchain 1.0` 之后，自定义 state 不再支持 Pydantic 模型或 dataclass，只支持 `TypedDict`。

你可以通过中间件或通过 `state_schema` 在创建智能体时显式指定这个状态结构，并在执行过程中对其进行读写，用于实现：

- 自定义记忆字段
- 统计与监控（如 token 用量）
- 特定业务相关的状态持久化

---

## 流式（Streaming）

智能体可以以流式方式返回结果，让你在长流程中 **实时看到中间进度**，而不是等到整个流程结束。

```python
for chunk in agent.stream(
    {
        "messages": [
            {"role": "user", "content": "Search for AI news and summarize the findings"},
        ]
    },
    stream_mode="values",
):
    latest_message = chunk["messages"][-1]

    if latest_message.content:
        # 输出模型当前生成的内容
        print(f"Agent: {latest_message.content}")
    elif latest_message.tool_calls:
        # 输出当前即将调用的工具名
        print(f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}")
```

这非常适合构建带有“即时反馈”的应用，例如聊天助手、Dashboard、CLI 工具等。

---

## 中间件（Middleware）

中间件是智能体的“扩展点”，用于在执行的不同阶段插入自定义逻辑。常见用途包括：

- 在模型调用前预处理状态（例如裁剪历史消息、注入额外上下文）
- 在模型响应后进行修改或验证（例如安全策略、输出校验、Guardrails）
- 自定义工具错误处理（如上文 `handle_tool_errors` 示例）
- 基于当前状态和上下文进行动态模型选择
- 记录日志、埋点、监控和分析

通过中间件，你可以在 **不修改核心智能体逻辑** 的前提下，对其行为进行强大的扩展和细粒度控制。

---

*本文档由 LangChain 官方文档翻译而来，原文见 [Agents](https://docs.langchain.com/oss/python/langchain/agents)。*

