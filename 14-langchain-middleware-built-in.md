## 14. 内置中间件（Built-in middleware）

> 原文链接: https://docs.langchain.com/oss/python/langchain/middleware/built-in

为常见智能体场景准备的预构建中间件。

LangChain 为常见用例提供了一组预构建中间件。这些中间件都可以直接用于生产环境，并且可以根据你的具体需求进行配置。

---

## 与提供商无关的中间件（Provider-agnostic middleware）

以下中间件可以与任意 LLM 提供商一起使用：

| 中间件                                      | 描述                                                                 |
| ------------------------------------------- | -------------------------------------------------------------------- |
| **Summarization**（摘要）                   | 在接近 token 上限时自动总结对话历史，保留最近消息并压缩较早上下文。  |
| **Human-in-the-loop**（人在回路）           | 在工具调用执行前暂停，由人类进行审批。                              |
| **Model call limit**（模型调用上限）        | 限制模型调用次数，以防止成本过高。                                  |
| **Tool call limit**（工具调用上限）         | 通过限制调用次数来控制工具执行。                                    |
| **Model fallback**（模型回退）              | 主模型失败时自动回退到备用模型。                                    |
| **PII detection**（PII 检测）               | 检测并处理个人可识别信息（PII）。                                   |
| **To-do list**（待办列表）                  | 让智能体具备任务规划和跟踪能力。                                    |
| **LLM tool selector**（工具选择器）         | 使用 LLM 在调用主模型前先筛选出相关工具。                           |
| **Tool retry**（工具重试）                  | 自动对失败的工具调用进行指数退避重试。                              |
| **Model retry**（模型重试）                 | 自动对失败的模型调用进行指数退避重试。                              |
| **LLM tool emulator**（工具模拟器）         | 使用 LLM 模拟工具执行，便于测试。                                   |
| **Context editing**（上下文编辑）           | 通过清理或裁剪工具调用结果来管理对话上下文。                        |
| **Shell tool**（Shell 工具）                | 为智能体暴露持久化 Shell 会话以执行命令。                           |
| **File search**（文件搜索）                 | 提供基于 Glob 和 Grep 的文件系统搜索工具。                          |

下面选取几个核心中间件进行简要说明和示例。

---

## Summarization（摘要中间件）

**用途：**

- 对话较长，可能超过上下文窗口；
- 多轮对话，需要保留全局语境；
- 希望在不丢失关键信息的前提下压缩历史。

**API 参考：**`SummarizationMiddleware`

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    model="gpt-4o",
    tools=[your_weather_tool, your_calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",         # 用于生成摘要的模型
            trigger=("tokens", 4000),    # 当 token 数 >= 4000 时触发摘要
            keep=("messages", 20),       # 摘要后保留最近 20 条消息
        ),
    ],
)
```

### 配置选项（关键字段）

> 下面的 `fraction` 条件依赖于模型的 profile 数据（`langchain>=1.1`）。如果没有 profile，可以手动指定。

```python
from langchain.chat_models import init_chat_model

custom_profile = {
    "max_input_tokens": 100_000,
    # ...
}
model = init_chat_model("gpt-4o", profile=custom_profile)
```

- **model**（必填）
  - 用于生成摘要的模型（字符串 ID 或 `BaseChatModel` 实例）。

- **trigger**
  - 触发摘要的条件，可以是单个条件或条件列表（列表时为“任一满足即触发”）：
    - `("fraction", 0.8)`：上下文达到模型最大长度的 80%；
    - `("tokens", 4000)`：总 token 数达到 4000；
    - `("messages", 10)`：消息数达到 10。

- **keep**（默认 `("messages", 20)`）
  - 摘要后要保留多少上下文，只能指定一种：
    - `("fraction", 0.3)`：保留上下文窗口的 30%；
    - `("tokens", 1000)`：保留 1000 个 token；
    - `("messages", 20)`：保留最近 20 条消息。

- **summary_prompt / summary_prefix / trim_tokens_to_summarize** 等
  - 控制摘要提示词、摘要前缀和用于摘要的最大 token 数等，具体可见官方 API 文档。

**完整示例（单条件 / 多条件 /  fraction）：**

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

# 单条件：tokens >= 4000 时触发
agent = create_agent(
    model="gpt-4o",
    tools=[your_weather_tool, your_calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",
            trigger=("tokens", 4000),
            keep=("messages", 20),
        ),
    ],
)

# 多条件：tokens >= 3000 或 messages >= 6
agent2 = create_agent(
    model="gpt-4o",
    tools=[your_weather_tool, your_calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",
            trigger=[
                ("tokens", 3000),
                ("messages", 6),
            ],
            keep=("messages", 20),
        ),
    ],
)

# 使用 fraction 作为阈值
agent3 = create_agent(
    model="gpt-4o",
    tools=[your_weather_tool, your_calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",
            trigger=("fraction", 0.8),  # 上下文达到 80%
            keep=("fraction", 0.3),     # 保留 30%
        ),
    ],
)
```

---

## Human-in-the-loop（人在回路）

**用途：**

- 高风险操作（数据库写入、资金操作等）需要人工审批；
- 合规要求必须有人审查；
- 长对话中希望由人类指导智能体策略。

**API 参考：**`HumanInTheLoopMiddleware`

该中间件会在某些工具调用前插入“中断（interrupt）”，前端可以通过 `interrupt` 信息展示审批界面（如 approve / reject / edit），并将用户决定再传回智能体继续执行。

（具体代码较长，可参考官方 human-in-the-loop 示例。）

---

## Model / Tool 限制与重试

### Model call limit / Tool call limit

- **Model call limit**：限制单次 run 或整个会话中的模型调用次数，避免意外循环或高额费用。
- **Tool call limit**：类似，但针对工具调用次数进行限制。

这类中间件通常通过计数器 + 阈值的方式实现，超出后会抛出错误或返回特定提示。

### Model retry / Tool retry

- **Model retry**：为模型调用添加自动重试和指数退避逻辑，适合处理网络抖动、临时错误等；
- **Tool retry**：为工具调用添加同样的重试机制。

在创建智能体时加入这些中间件即可自动获得更健壮的调用链。

---

## PII 检测（PII detection）与自定义 PII 类型

PII 检测中间件可以帮助你在对话中发现和处理个人可识别信息（PII），例如：
- 邮箱、电话号码、地址；
- 身份证号、信用卡号等。

通常可以配置：
- 检测哪些类型的 PII；
- 发现后是替换（mask）、删除，还是阻止继续输出；
- 是否记录相关日志以满足审计需求。

你也可以自定义 PII 类型，通过正则或自定义逻辑扩展检测规则。

---

## To-do list（待办列表中间件）

为智能体提供“任务规划 + 跟踪”能力，例如：
- 将复杂指令拆分为多个子任务；
- 记录每个任务的状态（待办 / 进行中 / 完成）；
- 在对话中更新和展示任务进度。

适合构建“智能执行助手”、自动化流程执行等场景。

---

## LLM tool selector（工具选择器）

在调用主模型前，可以先用一个轻量模型 / 单独中间件，基于用户请求选择：
- 哪些工具可能相关；
- 哪些工具应被禁用或忽略。

这对于：
- 工具数量很多；
- 某些工具代价较高；
- 需要基于上下文动态裁剪工具集

的场景非常有用，可以降低成本并提高调用精度。

---

## LLM tool emulator（工具模拟器）

在测试阶段，你可能并不希望真正调用外部 API 或风险操作。

LLM tool emulator 中间件可以：
- 不实际调用工具，而是用 LLM“假装”执行工具；
- 根据工具描述和参数生成模拟结果；
- 帮助你在无真实依赖的环境下调试智能体逻辑。

---

## Context editing（上下文编辑）

Context editing 中间件可以帮助你在达到 token 上限时“整理对话上下文”，最常见的是清理旧的工具结果。

典型策略：`ClearToolUsesEdit` —— 清除较早的工具输出，保留最近 N 个工具结果。

```python
from langchain.agents import create_agent
from langchain.agents.middleware import ContextEditingMiddleware, ClearToolUsesEdit

agent = create_agent(
    model="gpt-4o",
    tools=[search_tool, your_calculator_tool, database_tool],
    middleware=[
        ContextEditingMiddleware(
            edits=[
                ClearToolUsesEdit(
                    trigger=2000,          # token 数达到 2000 时触发
                    keep=3,                # 保留最近 3 个工具结果
                    clear_tool_inputs=False,
                    exclude_tools=[],
                    placeholder="[cleared]",  # 被清理内容的占位符
                ),
            ],
        ),
    ],
)
```

这样既能控制上下文长度，又能保留最近的关键工具调用结果。

---

## Shell tool（Shell 工具中间件）

Shell 工具中间件为智能体提供一个**持久化的 Shell 会话**，适合：
- 执行系统命令；
- 部署 / 运维自动化；
- 运行脚本、文件操作和测试流程。

> 安全提示：应根据部署环境选择合适的执行策略（`HostExecutionPolicy`、`DockerExecutionPolicy` 或 `CodexSandboxExecutionPolicy`），以匹配你的安全要求。

> 限制：当前持久化 Shell 会话尚不支持与“人在回路中断”配合使用。

**API 参考：**`ShellToolMiddleware`

```python
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ShellToolMiddleware,
    HostExecutionPolicy,
)

agent = create_agent(
    model="gpt-4o",
    tools=[search_tool],
    middleware=[
        ShellToolMiddleware(
            workspace_root="/workspace",       # Shell 会话的工作目录
            execution_policy=HostExecutionPolicy(),  # 执行策略
        ),
    ],
)
```

### 重要配置项

- **workspace_root**：Shell 会话的根目录
- **startup_commands / shutdown_commands**：会话启动 / 关闭时自动执行的命令
- **execution_policy**：执行策略（宿主机 / Docker / Sandbox）
- **redaction_rules**：输出脱敏规则（如隐藏 API Key）
- **shell_command**：指定 Shell 可执行文件（默认 `/bin/bash`）
- **env**：为 Shell 会话注入的环境变量

---

## File search（文件搜索中间件）

文件搜索中间件为智能体提供：
- **Glob 搜索**：按模式快速匹配文件（如 `**/*.py`、`src/**/*.ts`）；
- **Grep 搜索**：基于正则在文件内容中搜索；

**API 参考：**`FilesystemFileSearchMiddleware`

```python
from langchain.agents import create_agent
from langchain.agents.middleware import FilesystemFileSearchMiddleware

agent = create_agent(
    model="gpt-4o",
    tools=[],
    middleware=[
        FilesystemFileSearchMiddleware(
            root_path="/workspace",  # 搜索的根目录
            use_ripgrep=True,         # 优先使用 ripgrep
        ),
    ],
)
```

常见用法：
- 代码库探索和分析；
- 按文件名模式查找文件；
- 在大规模代码库中通过正则查找特定片段。

该中间件会为智能体注入：
- `glob_search`：匹配文件路径，并按修改时间排序；
- `grep_search`：按内容搜索，并支持多种输出模式（仅文件列表 / 匹配内容 / 计数）。

---

## 针对特定提供商的中间件（Provider-specific middleware）

这些中间件针对特定 LLM 提供商进行了优化。详情和完整示例请参考各提供商文档：

- **Anthropic**：为 Claude 模型提供提示缓存、bash 工具、文本编辑器、记忆和文件搜索等中间件。
- **OpenAI**：为 OpenAI 模型提供内容审核（content moderation）中间件。

---

*本文档由 LangChain 官方文档翻译而来*
