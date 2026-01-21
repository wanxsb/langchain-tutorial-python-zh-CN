## 32. LangSmith 可观测性（LangSmith Observability）

> 原文链接: https://docs.langchain.com/oss/python/langchain/observability

在使用 LangChain 构建和运行智能体时，你需要了解它们的行为：
- 调用了哪些工具
- 生成了什么提示词
- 如何做决策

使用 `create_agent` 构建的 LangChain 智能体自动支持通过 LangSmith 进行追踪（tracing）。LangSmith 是一个用于捕获、调试、评估和监控 LLM 应用行为的平台。

**Traces（轨迹）** 记录智能体执行的每一步：
- 从初始用户输入到最终响应
- 包括所有工具调用、模型交互和决策点

这些执行数据帮助你：
- 调试问题
- 评估不同输入下的性能
- 监控生产环境中的使用模式

本指南说明如何为 LangChain 智能体启用追踪，并使用 LangSmith 分析其执行。

---

## 前置条件（Prerequisites）

开始前，请确保：

- **LangSmith 账户**：在 smith.langchain.com 注册（免费）或登录
- **LangSmith API Key**：按照“创建 API Key 指南”获取

---

## 启用追踪（Enable tracing）

所有 LangChain 智能体自动支持 LangSmith 追踪。要启用它，请设置以下环境变量：

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=<your-api-key>
```

---

## 快速开始（Quickstart）

无需额外代码即可将轨迹记录到 LangSmith。只需像往常一样运行智能体代码：

```python
from langchain.agents import create_agent


def send_email(to: str, subject: str, body: str):
    """Send an email to a recipient."""
    # ... email sending logic
    return f"Email sent to {to}"


def search_web(query: str):
    """Search the web for information."""
    # ... web search logic
    return f"Search results for: {query}"


agent = create_agent(
    model="gpt-4o",
    tools=[send_email, search_web],
    system_prompt="You are a helpful assistant that can send emails and search the web."
)

# 运行智能体 - 所有步骤将自动被追踪
response = agent.invoke({
    "messages": [{"role": "user", "content": "Search for the latest AI news and email a summary to [email protected]"}]
})
```

默认情况下，轨迹将记录到名为 `default` 的项目中。要配置自定义项目名称，请参见“记录到项目（Log to a project）”。

---

## 选择性追踪（Trace selectively）

你可以选择使用 LangSmith 的 `tracing_context` 上下文管理器来追踪特定调用或应用的部分：

```python
import langsmith as ls

# 这将被追踪
with ls.tracing_context(enabled=True):
    agent.invoke({"messages": [{"role": "user", "content": "Send a test email to [email protected]"}]})

# 这不会被追踪（如果未设置 LANGSMITH_TRACING）
agent.invoke({"messages": [{"role": "user", "content": "Send another email"}]})
```

---

## 记录到项目（Log to a project）

### 静态设置（Statically）

你可以通过设置 `LANGSMITH_PROJECT` 环境变量为整个应用设置自定义项目名称：

```bash
export LANGSMITH_PROJECT=my-agent-project
```

### 动态设置（Dynamically）

你可以为特定操作以编程方式设置项目名称：

```python
import langsmith as ls

with ls.tracing_context(project_name="email-agent-test", enabled=True):
    response = agent.invoke({
        "messages": [{"role": "user", "content": "Send a welcome email"}]
    })
```

---

## 向轨迹添加元数据（Add metadata to traces）

你可以使用自定义元数据和标签来注释轨迹：

```python
response = agent.invoke(
    {"messages": [{"role": "user", "content": "Send a welcome email"}]},
    config={
        "tags": ["production", "email-assistant", "v1.0"],
        "metadata": {
            "user_id": "user_123",
            "session_id": "session_456",
            "environment": "production"
        }
    }
)
```

`tracing_context` 也接受标签和元数据，用于细粒度控制：

```python
with ls.tracing_context(
    project_name="email-agent-test",
    enabled=True,
    tags=["production", "email-assistant", "v1.0"],
    metadata={"user_id": "user_123", "session_id": "session_456", "environment": "production"}
):
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "Send a welcome email"}]}
    )
```

这些自定义元数据和标签将附加到 LangSmith 中的轨迹。

要了解更多关于如何使用轨迹来调试、评估和监控智能体的信息，请参阅 LangSmith 文档。

---

*本文档由 LangChain 官方文档翻译而来*
