# 3. 快速入门

> 原文链接: https://docs.langchain.com/oss/python/langchain/quickstart

本快速入门将带您在几分钟内从简单设置到构建一个功能完整的 AI 智能体。

**LangChain 文档 MCP 服务器** 如果您正在使用 AI 编程助手或 IDE（例如 Claude Code 或 Cursor），您应该安装 LangChain 文档 MCP 服务器以充分利用它。这确保您的智能体能够访问最新的 LangChain 文档和示例。

## 要求

对于这些示例，您需要：
* 安装 LangChain 包
* 设置 Claude (Anthropic) 账户并获取 API 密钥
* 在终端中设置 `ANTHROPIC_API_KEY` 环境变量

虽然这些示例使用 Claude，但您可以通过更改代码中的模型名称并设置相应的 API 密钥来使用任何支持的模型。

## 构建基础智能体

首先创建一个简单的智能体，它可以回答问题并调用工具。该智能体将使用 Claude Sonnet 4.5 作为其语言模型，一个基本的天气函数作为工具，以及一个简单的提示来指导其行为。

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """获取指定城市的天气。"""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="claude-sonnet-4-5-20250929",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",  # 你是一个乐于助人的助手
)

# 运行智能体
agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather in sf"}]}
)
```

要了解如何使用 LangSmith 跟踪您的智能体，请参阅 [LangSmith 文档](https://docs.langchain.com/oss/python/langchain/langsmith)。

## 构建真实世界的智能体

接下来，构建一个实用的天气预报智能体，展示关键的生产概念：
1. **详细的系统提示** 以获得更好的智能体行为
2. **创建工具** 与外部数据集成
3. **模型配置** 以获得一致的响应
4. **结构化输出** 以获得可预测的结果
5. **对话记忆** 用于类似聊天的交互
6. **创建并运行智能体** 创建一个功能完整的智能体

让我们逐步完成每个步骤：

### 1. 定义系统提示

系统提示定义了智能体的角色和行为。保持其具体和可操作：

```python
SYSTEM_PROMPT = """You are an expert weather forecaster, who speaks in puns.

You have access to two tools:

- get_weather_for_location: use this to get the weather for a specific location
- get_user_location: use this to get the user's location

If a user asks you for the weather, make sure you know the location. If you can tell from the question that they mean wherever they are, use the get_user_location tool to find their location."""
```

### 2. 创建工具

工具允许模型通过调用您定义的函数与外部系统交互。工具可以依赖于运行时上下文，也可以与智能体记忆交互。

请注意下面的 `get_user_location` 工具如何使用运行时上下文：

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime

@tool
def get_weather_for_location(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

@dataclass
class Context:
    """Custom runtime context schema."""
    user_id: str

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """Retrieve user information based on user ID."""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"
```

工具应该被很好地记录：它们的名称、描述和参数名称成为模型提示的一部分。LangChain 的 `@tool` 装饰器添加元数据，并通过 `ToolRuntime` 参数启用运行时注入。

### 3. 配置模型

为您的用例设置具有正确参数的语言模型：

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "claude-sonnet-4-5-20250929",
    temperature=0.5,
    timeout=10,
    max_tokens=1000
)
```

根据选择的模型和提供商，初始化参数可能有所不同；请参阅它们的参考页面以获取详细信息。

### 4. 定义响应格式

如果需要智能体响应匹配特定模式，可以选择定义结构化响应格式。

```python
from dataclasses import dataclass

# 这里我们使用 dataclass，也同样支持 Pydantic 模型。
@dataclass
class ResponseFormat:
    """智能体响应的结构化模式。"""
    # 搞笑双关回复（必填）
    punny_response: str
    # 如果有的话，关于天气的有趣信息
    weather_conditions: str | None = None
```

### 5. 添加记忆

向智能体添加记忆以在交互之间维护状态。这允许智能体记住先前的对话和上下文。

```python
from langgraph.checkpoint.memory import InMemorySaver

# 使用内存检查点保存对话状态
checkpointer = InMemorySaver()
```

在生产环境中，使用持久化检查点，将数据保存到数据库。有关更多详细信息，请参阅[添加和管理记忆](https://docs.langchain.com/oss/python/langchain/memory)。

### 6. 创建并运行智能体

现在将所有组件组装到智能体中并运行它！

```python
from langchain.agents.structured_output import ToolStrategy

agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_user_location, get_weather_for_location],
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat),
    checkpointer=checkpointer
)

# `thread_id` 是一次对话的唯一标识符
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather outside?"}]},
    config=config,
    context=Context(user_id="1")
)

print(response['structured_response'])
# ResponseFormat(
#     punny_response="Florida is still having a 'sun-derful' day! The sunshine is playing 'ray-dio' hits all day long! I'd say it's the perfect weather for some 'solar-bration'! If you were hoping for rain, I'm afraid that idea is all 'washed up' - the forecast remains 'clear-ly' brilliant!",
#     weather_conditions="It's always sunny in Florida!"
# )


# 注意：使用相同的 `thread_id` 可以继续这段对话。
response = agent.invoke(
    {"messages": [{"role": "user", "content": "thank you!"}]},
    config=config,
    context=Context(user_id="1")
)

print(response['structured_response'])
# ResponseFormat(
#     punny_response="You're 'thund-erfully' welcome! It's always a 'breeze' to help you stay 'current' with the weather. I'm just 'cloud'-ing around waiting to 'shower' you with more forecasts whenever you need them. Have a 'sun-sational' day in the Florida sunshine!",
#     weather_conditions=None
# )
```

### 完整示例代码

```python
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.structured_output import ToolStrategy


# 定义系统提示
SYSTEM_PROMPT = """You are an expert weather forecaster, who speaks in puns.

You have access to two tools:

- get_weather_for_location: use this to get the weather for a specific location
- get_user_location: use this to get the user's location

If a user asks you for the weather, make sure you know the location. If you can tell from the question that they mean wherever they are, use the get_user_location tool to find their location."""

# 定义上下文结构
@dataclass
class Context:
    """自定义运行时上下文结构。"""
    user_id: str

# 定义工具
@tool
def get_weather_for_location(city: str) -> str:
    """获取指定城市的天气。"""
    return f"It's always sunny in {city}!"

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """基于用户 ID 获取用户位置信息。"""
    user_id = runtime.context.user_id
    return "Florida" if user_id == "1" else "SF"

# 配置模型
model = init_chat_model(
    "claude-sonnet-4-5-20250929",
    temperature=0
)

# 定义响应格式
@dataclass
class ResponseFormat:
    """智能体响应的结构化模式。"""
    # 搞笑双关回复（必填）
    punny_response: str
    # 如果有的话，关于天气的有趣信息
    weather_conditions: str | None = None

# 设置记忆
checkpointer = InMemorySaver()

# 创建智能体
agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    tools=[get_user_location, get_weather_for_location],
    context_schema=Context,
    response_format=ToolStrategy(ResponseFormat),
    checkpointer=checkpointer
)

# 运行智能体
# `thread_id` 是一次对话的唯一标识符
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [{"role": "user", "content": "what is the weather outside?"}]},
    config=config,
    context=Context(user_id="1")
)

print(response['structured_response'])
# ResponseFormat(
#     punny_response="Florida is still having a 'sun-derful' day! The sunshine is playing 'ray-dio' hits all day long! I'd say it's the perfect weather for some 'solar-bration'! If you were hoping for rain, I'm afraid that idea is all 'washed up' - the forecast remains 'clear-ly' brilliant!",
#     weather_conditions="It's always sunny in Florida!"
# )


# 注意：使用相同的 `thread_id` 可以继续这段对话。
response = agent.invoke(
    {"messages": [{"role": "user", "content": "thank you!"}]},
    config=config,
    context=Context(user_id="1")
)

print(response['structured_response'])
# ResponseFormat(
#     punny_response="You're 'thund-erfully' welcome! It's always a 'breeze' to help you stay 'current' with the weather. I'm just 'cloud'-ing around waiting to 'shower' you with more forecasts whenever you need them. Have a 'sun-sational' day in the Florida sunshine!",
#     weather_conditions=None
# )
```

要了解如何使用 LangSmith 跟踪您的智能体，请参阅 [LangSmith 文档](https://docs.langchain.com/oss/python/langchain/langsmith)。

恭喜！您现在拥有一个可以执行以下操作的 AI 智能体：
* **理解上下文** 并记住对话
* **智能使用多个工具**
* **以一致的格式提供结构化响应**
* **通过上下文处理用户特定信息**
* **在交互之间维护对话状态**

---

*本文档由 LangChain 官方文档翻译而来*
