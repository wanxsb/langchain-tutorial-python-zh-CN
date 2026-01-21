## 8. 工具（Tools）

> 原文链接: https://docs.langchain.com/oss/python/langchain/tools

Tools 扩展了智能体（Agents）的能力——允许它们获取实时数据、执行代码、查询外部数据库，以及触发现实世界中的操作。本质上，工具就是带有明确输入/输出 schema 的可调用函数，这些 schema 会传递给聊天模型。模型再根据会话上下文，决定**何时**调用工具，以及**用什么参数**调用工具。

要了解模型在底层如何处理工具调用，请参考文档中的 **Tool calling** 小节。

---

## 创建工具（Create tools）

### 基本工具定义（Basic tool definition）

创建工具最简单的方式是使用 `@tool` 装饰器。默认情况下，函数的 docstring 会成为工具的描述，帮助模型理解在什么场景下应当使用该工具：

```python
from langchain.tools import tool

@tool
def search_database(query: str, limit: int = 10) -> str:
    """在客户数据库中根据查询条件检索记录。

    Args:
        query: 要搜索的关键词
        limit: 返回结果的最大数量
    """
    return f"Found {limit} results for '{query}'"
```

类型注解是必需的，因为它们用来定义工具输入的 schema。docstring 应当简洁明确，以便模型正确理解工具的用途和使用方式。

部分聊天模型（例如 OpenAI、Anthropic、Gemini 等）还提供了一些**内置服务器端工具**（如网页搜索、代码执行环境等），这些工具在提供商服务器上执行。你可以在对应提供商的集成文档中查看如何启用和使用这些工具。

---

### 自定义工具属性（Customize tool properties）

#### 自定义工具名称（Custom tool name）

默认情况下，工具名来自函数名。如果你希望给模型一个更清晰或更稳定的名称，可以显式指定：

```python
from langchain.tools import tool

@tool("web_search")  # 自定义工具名称
def search(query: str) -> str:
    """在网络上搜索信息。"""
    return f"Results for: {query}"

print(search.name)  # web_search
```

#### 自定义工具描述（Custom tool description）

你也可以覆盖自动生成的描述，以便更精细地引导模型：

```python
from langchain.tools import tool

@tool(
    "calculator",
    description="执行四则运算和简单数学计算。遇到任何数学相关问题都应优先使用此工具。",
)
def calc(expression: str) -> str:
    """计算给定表达式的结果。"""
    return str(eval(expression))
```

---

### 高级 Schema 定义（Advanced schema definition）

对于较复杂的输入，你可以使用 Pydantic / BaseModel 来定义参数结构：

```python
from pydantic import BaseModel, Field
from typing import Literal
from langchain.tools import tool

class WeatherInput(BaseModel):
    """用于天气查询的输入结构。"""
    location: str = Field(description="城市名称或坐标")
    units: Literal["celsius", "fahrenheit"] = Field(
        default="celsius",
        description="温度单位偏好",
    )
    include_forecast: bool = Field(
        default=False,
        description="是否包含未来 5 天的天气预报",
    )


@tool(args_schema=WeatherInput)
def get_weather(
    location: str,
    units: str = "celsius",
    include_forecast: bool = False,
) -> str:
    """获取当前天气以及可选的未来预报。"""
    temp = 22 if units == "celsius" else 72
    result = f"Current weather in {location}: {temp} degrees {units[0].upper()}"
    if include_forecast:
        result += "\nNext 5 days: Sunny"
    return result
```

通过这种方式，模型可以看到更丰富的参数描述和约束，从而更好地构造调用参数。

---

### 保留参数名（Reserved argument names）

以下参数名被 LangChain 内部保留，**不能**作为工具函数的参数名使用，否则会在运行时报错：

- `config`：内部用于传递 `RunnableConfig`
- `runtime`：用于注入 `ToolRuntime`，让工具访问状态、上下文、store 等

如需访问运行时信息，应通过 `ToolRuntime` 参数，而不是自己使用这些保留名称。

---

## 访问上下文（Accessing context）

如果工具能够访问智能体的状态、运行时上下文和长期记忆，它就能做出更具上下文感知的决策、生成更个性化的回复，并在多轮对话间“记住”信息。

`ToolRuntime` 提供了一种在工具执行时注入依赖（如数据库连接、用户 ID、配置对象等）的方式，使工具更加易于测试和复用。

`ToolRuntime` 中常用的能力包括：

- `state`：执行过程中的可变状态（如消息列表、计数器、自定义字段等）
- `context`：不可变的配置（如用户 ID、会话信息、应用级配置）
- `store`：跨会话的持久存储（长期记忆）
- `stream_writer`：在工具执行中向外流式输出进度信息或中间结果
- `config`：本次调用使用的 `RunnableConfig`
- `tool_call_id`：当前工具调用的唯一标识

---

### 使用 `ToolRuntime` 访问状态

在工具签名中加入 `runtime: ToolRuntime` 参数即可访问所有运行时信息；该参数对模型不可见，不会出现在工具 schema 里。

#### 在工具内部访问消息状态

```python
from langchain.tools import tool, ToolRuntime

@tool
def summarize_conversation(runtime: ToolRuntime) -> str:
    """总结当前对话的整体情况。"""
    messages = runtime.state["messages"]

    human_msgs = sum(1 for m in messages if m.__class__.__name__ == "HumanMessage")
    ai_msgs = sum(1 for m in messages if m.__class__.__name__ == "AIMessage")
    tool_msgs = sum(1 for m in messages if m.__class__.__name__ == "ToolMessage")

    return (
        f"对话中共有 {human_msgs} 条用户消息，"
        f"{ai_msgs} 条 AI 响应，{tool_msgs} 条工具消息。"
    )
```

#### 访问自定义状态字段

```python
from langchain.tools import tool, ToolRuntime

@tool
def get_user_preference(pref_name: str, runtime: ToolRuntime) -> str:
    """获取用户在对话状态中存储的偏好设置。"""
    preferences = runtime.state.get("user_preferences", {})
    return preferences.get(pref_name, "Not set")
```

---

## 内存 / Store（持久存储）

通过 `runtime.store` 可以在对话之间访问和更新长期数据（如用户档案、历史记录等）。

```python
from typing import Any
from langgraph.store.memory import InMemoryStore
from langchain.tools import tool, ToolRuntime


@tool
def get_user_info(user_id: str, runtime: ToolRuntime) -> str:
    """根据用户 ID 查询用户信息。"""
    store = runtime.store
    user_info = store.get(("users",), user_id)
    return str(user_info.value) if user_info else "Unknown user"


@tool
def save_user_info(user_id: str, user_info: dict[str, Any], runtime: ToolRuntime) -> str:
    """保存或更新用户信息。"""
    store = runtime.store
    store.put(("users",), user_id, user_info)
    return "Successfully saved user info."
```

在生产环境中，你通常会使用基于数据库或外部存储的 store 实现，而不仅仅是 `InMemoryStore`。

---

## 流写器（Stream writer）

通过 `runtime.stream_writer`，工具可以在执行过程中向外流式发送自定义更新信息，用于实时向用户展示进度。这必须在 LangGraph 的执行上下文中使用。

```python
from langchain.tools import tool, ToolRuntime

@tool
def get_weather(city: str, runtime: ToolRuntime) -> str:
    """获取指定城市的天气。"""
    writer = runtime.stream_writer

    # 在执行过程中流式输出进度信息
    writer(f"正在查询城市 {city} 的天气数据……")
    writer(f"已成功获取城市 {city} 的天气数据。")

    return f"It's always sunny in {city}!"
```

---

*本文档由 LangChain 官方文档翻译而来，原文见 [Tools](https://docs.langchain.com/oss/python/langchain/tools)。*

