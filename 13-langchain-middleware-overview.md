## 13. 中间件概述（Middleware Overview）

> 原文链接: https://docs.langchain.com/oss/python/langchain/middleware/overview

在每一步精细控制和自定义智能体的执行过程。

中间件（Middleware）提供了一种方式，让你可以更紧密地控制智能体内部发生的事情。它在以下场景中非常有用：

- **行为追踪**：通过日志、埋点、分析与调试跟踪智能体行为。
- **请求 / 响应改写**：在模型调用前后修改提示词（prompt）、工具选择和输出格式。
- **可靠性增强**：添加重试、回退（fallback）和提前终止逻辑。
- **策略与安全**：实现速率限制、Guardrails、PII（敏感信息）检测等。

你可以在调用 `create_agent` 时，通过 `middleware` 参数添加一个或多个中间件：

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware, HumanInTheLoopMiddleware

agent = create_agent(
    model="gpt-4o",
    tools=[...],
    middleware=[
        SummarizationMiddleware(...),      # 自动对长对话做摘要
        HumanInTheLoopMiddleware(...),     # 在关键步骤引入人工审批
    ],
)
```

---

## 智能体循环（The agent loop）

核心的智能体循环大致包含以下步骤：

1. 调用模型（Model），让其基于当前状态和消息进行推理；
2. 根据模型输出选择并调用工具（Tools）；
3. 将工具结果反馈给模型，进入下一轮推理；
4. 当模型不再请求任何工具调用时，生成最终回答并结束循环。

中间件在这一循环中暴露了多个钩子（hook），你可以在每一步“之前 / 之后”插入自定义逻辑，例如：

- **before_model / after_model**：模型调用前后拦截与处理消息、状态；
- **wrap_model_call**：统一包装模型调用，加入重试、日志或模型路由等逻辑；
- **wrap_tool_call**：在工具调用前后做参数检查、错误处理或安全审计；
- **动态系统提示 / 动态上下文**：根据当前状态和上下文生成 system prompt。

这些钩子让你可以在不修改智能体核心逻辑的前提下，灵活扩展和控制执行流程。

---

## 更多资源（Additional resources）

- **Built-in middleware** — 了解 LangChain 为常见用例提供的内置中间件（如摘要、日志、人类在回路等）。
- **Custom middleware** — 学习如何使用钩子和装饰器构建自己的中间件。
- **Middleware API reference** — 查阅中间件相关的完整 API 参考文档。
- **Testing agents** — 使用 LangSmith 测试和评估你的智能体行为与质量。

---

*本文档由 LangChain 官方文档翻译而来*

