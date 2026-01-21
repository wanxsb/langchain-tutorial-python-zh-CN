## 1. LangChain 概述

> 原文链接: https://docs.langchain.com/oss/python/langchain/overview

LangChain 是一个开源框架，具有预构建的智能体架构和适用于任何模型或工具的集成——因此您可以构建能够随着生态系统快速演进而适应的智能体

LangChain 是开始构建由 LLM 驱动的智能体和应用程序的最简单方法。只需不到 10 行代码，您就可以连接到 OpenAI、Anthropic、Google 等。LangChain 提供了预构建的智能体架构和模型集成，帮助您快速入门，并将 LLM 无缝集成到您的智能体和应用程序中。

如果您想快速构建智能体和自主应用程序，我们建议您使用 LangChain。当您有更高级的需求，需要结合确定性和智能体工作流、大量自定义以及仔细控制的延迟时，请使用 LangGraph，我们的低级智能体编排框架和运行时。LangChain 智能体构建在 LangGraph 之上，以提供持久执行、流式传输、人在回路、持久化等功能。对于基本的 LangChain 智能体使用，您不需要了解 LangGraph。

## 创建智能体

```python
# 安装 langchain 及其 Anthropic 集成
# pip install -qU langchain "langchain[anthropic]"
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

请参阅[安装说明](https://docs.langchain.com/oss/python/langchain/install)和[快速入门指南](https://docs.langchain.com/oss/python/langchain/quickstart)，开始使用 LangChain 构建您自己的智能体和应用程序。

## 核心优势

### 标准化模型接口

不同的提供商有独特的 API 来与模型交互，包括响应格式。LangChain 标准化了您与模型的交互方式，因此您可以无缝切换提供商并避免锁定。

[了解更多](https://docs.langchain.com/oss/python/langchain/models)

### 易于使用、高度灵活的智能体

LangChain 的智能体抽象设计易于入门，让您可以用不到 10 行代码构建一个简单的智能体。但它也提供了足够的灵活性，让您能够进行所有您想要的上下文工程。

[了解更多](https://docs.langchain.com/oss/python/langchain/agents)

### 构建在 LangGraph 之上

LangChain 的智能体构建在 LangGraph 之上。这使我们能够利用 LangGraph 的持久执行、人在回路支持、持久化等功能。

[了解更多](https://docs.langchain.com/oss/python/langchain/langgraph)

### 使用 LangSmith 进行调试

通过可视化工具深入了解复杂的智能体行为，这些工具可以跟踪执行路径、捕获状态转换并提供详细的运行时指标。

[了解更多](https://docs.langchain.com/oss/python/langchain/langsmith)

---

*本文档由 LangChain 官方文档翻译而来*
