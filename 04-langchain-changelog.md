# 4. 更新日志

> 原文链接: https://docs.langchain.com/oss/python/releases/changelog

我们 Python 包的更新和改进日志

**订阅**：我们的更新日志包含一个 RSS 源，可以与 Slack、电子邮件、Discord 机器人（如 Readybot 或 RSS Feeds to Discord Bot）以及其他订阅工具集成。

## 2025 年 12 月 15 日

### `langchain` v1.2.0

* `create_agent`：通过工具上的新 `extras` 属性简化了对特定提供商工具参数和定义的支持。示例：
   * 特定提供商的配置，如 Anthropic 的程序化工具调用和工具搜索。
   * 内置工具，由 Anthropic、OpenAI 和其他提供商支持，在客户端执行。
* 支持智能体 `response_format` 中的严格模式遵循（参见 ProviderStrategy 文档）。

## 2025 年 12 月 8 日

### `langchain-google-genai` v4.0.0

我们重写了 Google GenAI 集成，以使用 Google 的统一生成式 AI SDK，该 SDK 在同一接口下提供对 Gemini API 和 Vertex AI Platform 的访问。这包括最小的破坏性更改以及 `langchain-google-vertexai` 中已弃用的包。

有关详细信息，请参阅[完整的发布说明和迁移指南](https://docs.langchain.com/oss/python/releases/changelog)。

## 2025 年 11 月 25 日

### `langchain` v1.1.0

* 模型配置文件：聊天模型现在通过 `.profile` 属性公开支持的功能和能力。这些数据来自 models.dev，这是一个提供模型能力数据的开源项目。
* 摘要中间件：更新以支持使用模型配置文件进行上下文感知摘要的灵活触发点。
* 结构化输出：`ProviderStrategy` 支持（原生结构化输出）现在可以从模型配置文件中推断。
* `create_agent` 的 SystemMessage：支持直接将 `SystemMessage` 实例传递给 `create_agent` 的 `system_prompt` 参数，启用高级功能，如缓存控制和结构化内容块。
* 模型重试中间件：新的中间件，用于自动重试失败的模型调用，具有可配置的指数退避。
* 内容审核中间件：OpenAI 内容审核中间件，用于检测和处理智能体交互中的不安全内容。支持检查用户输入、模型输出和工具结果。

## 2025 年 10 月 20 日

### v1.0.0

#### `langchain`

* [发布说明](https://docs.langchain.com/oss/python/releases/changelog)
* [迁移指南](https://docs.langchain.com/oss/python/releases/changelog)

#### `langgraph`

* [发布说明](https://docs.langchain.com/oss/python/releases/changelog)
* [迁移指南](https://docs.langchain.com/oss/python/releases/changelog)

如果您遇到任何问题或有反馈，请提交问题，以便我们改进。要查看 v0.x 文档，请访问[归档内容和 API 参考](https://docs.langchain.com/oss/python/releases/changelog)。

---

*本文档由 LangChain 官方文档翻译而来*
