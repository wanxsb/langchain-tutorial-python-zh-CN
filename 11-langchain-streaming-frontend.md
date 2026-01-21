## 11. 前端流式处理（Streaming Frontend）

> 原文链接: https://docs.langchain.com/oss/python/langchain/streaming/frontend

使用 LangChain 智能体、LangGraph 图和自定义 API 的实时流式能力，构建生成式 UI。

`useStream` React Hook 为 LangGraph 的流式能力提供了无缝集成。它帮你处理流式传输、状态管理和分支逻辑中的所有复杂细节，让你专注于构建优秀的生成式 UI 体验。

核心特性：
- **消息流式传输**：处理一串消息分片以组装成完整消息
- **自动状态管理**：自动管理消息、中断（interrupt）、加载状态和错误
- **对话分支**：从聊天历史中的任意点创建分支对话路径
- **与 UI 解耦的设计**：你可以自带组件和样式

---

## 安装（Installation）

安装 LangGraph SDK 以便在 React 应用中使用 `useStream` Hook。

（参考官方文档中的安装步骤，这里略。）

---

## 基本用法（Basic usage）

`useStream` Hook 可以连接到任意 LangGraph 图：
- 可以是你自己本地或自建服务暴露的端点
- 也可以是通过 LangSmith 部署的托管智能体

```tsx
import { useStream } from "@langchain/langgraph-sdk/react";

function Chat() {
  const stream = useStream({
    assistantId: "agent",
    // 本地开发
    apiUrl: "http://localhost:2024",
    // 生产部署（LangSmith 托管）
    // apiUrl: "https://your-deployment.us.langgraph.app"
  });

  const handleSubmit = (message: string) => {
    stream.submit({
      messages: [
        { content: message, type: "human" }
      ],
    });
  };

  return (
    <div>
      {stream.messages.map((message, idx) => (
        <div key={message.id ?? idx}>
          {message.type}: {message.content}
        </div>
      ))}

      {stream.isLoading && <div>Loading...</div>}
      {stream.error && <div>Error: {stream.error.message}</div>}
    </div>
  );
}
```

了解如何将智能体部署到 LangSmith，以获得可用于生产的托管能力，包括内置可观测性、认证和扩缩容。

### `useStream` 参数

- **assistantId**（string，必填）
  - 要连接的智能体 ID。
  - 使用 LangSmith 部署时，必须与部署面板中显示的 agent ID 一致。
  - 对于自定义 API 或本地开发，可以是你的服务用来标识智能体的任意字符串。

- **apiUrl**（string）
  - LangGraph 服务器的 URL。
  - 默认值为 `http://localhost:2024`（本地开发）。

- **apiKey**（string）
  - 用于认证的 API Key。
  - 连接到 LangSmith 上已部署的智能体时必需。

- **threadId**（string）
  - 连接到已有的线程，而不是创建新线程。
  - 适合用于恢复历史对话。

- **onThreadId**（(id: string) => void）
  - 当创建新线程时触发的回调。
  - 用于持久化 threadId，以便后续继续使用。

- **reconnectOnMount**（boolean | () => Storage）
  - 在组件挂载时自动恢复进行中的 run。
  - 设为 `true` 时使用 `sessionStorage`，也可以传入自定义的 Storage 函数。

- **onCreated**（(run: Run) => void）
  - 当新 run 被创建时调用。
  - 可用于持久化 run 元数据，便于之后恢复。

- **onError**（(error: Error) => void）
  - 流式过程中发生错误时调用。

- **onFinish**（(state: StateType, run?: Run) => void）
  - 流式完成并获得最终状态时调用。

- **onCustomEvent**（(data: unknown, context: { mutate }) => void）
  - 处理来自智能体通过 `writer` 发出的自定义事件。
  - 详见“自定义流式事件”小节。

- **onUpdateEvent**（(data: unknown, context: { mutate }) => void）
  - 处理每个图步骤后的状态更新事件。

- **onMetadataEvent**（(metadata: { run_id, thread_id }) => void）
  - 处理附带 run 和 thread 信息的元数据事件。

- **messagesKey**（string，默认 `"messages"`）
  - 图状态中存放消息数组的键名。

- **throttle**（boolean，默认 `true`）
  - 是否对状态更新进行节流，以提升渲染性能。
  - 如需“立即更新”效果，可以关闭节流。

- **initialValues**（StateType | null）
  - 在首次流式加载前显示的初始状态值。
  - 适合用于立即展示已缓存的线程数据。

### `useStream` 返回值

- **messages**（Message[]）
  - 当前线程中的全部消息，包括用户消息和 AI 消息。

- **values**（StateType）
  - 当前图状态的值。
  - 类型会从智能体或图的类型参数中推断。

- **isLoading**（boolean）
  - 是否正在进行流式请求。
  - 可用于展示加载指示器。

- **error**（Error | null）
  - 流式过程中发生的错误；无错误时为 `null`。

- **interrupt**（Interrupt | undefined）
  - 当前需要用户输入的中断（如人在回路审批请求）。

- **toolCalls**（ToolCallWithResult[]）
  - 所有消息中的工具调用，包括其结果和状态（`pending`、`completed` 或 `error`）。

- **submit(input, options?) => Promise<void>**
  - 向智能体提交新的输入。
  - 当从 interrupt 中继续时，可将 `input` 设为 `null` 并传入相应命令。
  - options 可包含：
    - `checkpoint`：用于对话分支
    - `optimisticValues`：用于乐观更新
    - `threadId`：用于乐观创建线程

- **stop() => void**
  - 立即停止当前流式传输。

- **joinStream(runId: string) => void**
  - 通过 run ID 恢复已有的流。
  - 通常与 `onCreated` 联合使用，实现手动流恢复。

- **setBranch(branch: string) => void**
  - 切换到会话历史中的其他分支。

- **getToolCalls(message) => ToolCall[]**
  - 获取某个 AI 消息对应的所有工具调用。

- **getMessagesMetadata(message) => MessageMetadata**
  - 获取某条消息的元数据，比如：
    - `langgraph_node`：标识消息来源节点
    - `firstSeenState`：用于分支管理

- **experimental_branchTree**（BranchTree）
  - 线程的树形表示，用于非消息型图中的高级分支控制。

---

## 线程管理（Thread management）

通过内置线程管理功能追踪会话。你可以访问当前线程 ID，并在新线程创建时收到通知：

```tsx
import { useState } from "react";
import { useStream } from "@langchain/langgraph-sdk/react";

function Chat() {
  const [threadId, setThreadId] = useState<string | null>(null);

  const stream = useStream({
    apiUrl: "http://localhost:2024",
    assistantId: "agent",
    threadId: threadId,
    onThreadId: setThreadId,
  });

  // 当创建新线程时，threadId 会被更新
  // 可以将它存入 URL 参数或 localStorage 以便持久化
}
```

推荐持久化 `threadId`，以便用户在刷新页面后继续先前对话。

### 刷新后恢复（Resume after page refresh）

通过设置 `reconnectOnMount: true`，`useStream` Hook 可以在组件挂载时自动恢复进行中的 run。这在页面刷新后继续流式处理时非常有用，确保在刷新期间生成的消息和事件不会丢失。

```tsx
const stream = useStream({
  apiUrl: "http://localhost:2024",
  assistantId: "agent",
  reconnectOnMount: true,
});
```

默认情况下，创建的 run ID 存储在 `window.sessionStorage` 中。你可以通过传入自定义存储函数来替换：

```tsx
const stream = useStream({
  apiUrl: "http://localhost:2024",
  assistantId: "agent",
  reconnectOnMount: () => window.localStorage,
});
```

如果你希望手动控制恢复过程，可以使用 run 回调持久化元数据，并通过 `joinStream` 恢复：

```tsx
import { useStream } from "@langchain/langgraph-sdk/react";

function Chat() {
  const stream = useStream({
    apiUrl: "http://localhost:2024",
    assistantId: "agent",
    onCreated: (run) => {
      // 持久化 run.id 以便之后恢复
      window.localStorage.setItem("lastRunId", run.id);
    },
  });

  const resume = () => {
    const runId = window.localStorage.getItem("lastRunId");
    if (runId) {
      stream.joinStream(runId);
    }
  };

  // ... UI 中提供一个按钮调用 resume()
}
```

---

## 乐观更新（Optimistic updates）

`useStream` 支持乐观更新，让 UI 可以在服务器响应之前先行显示预期结果，从而提升交互流畅性。

### 乐观创建线程（Optimistic thread creation）

你可以在服务器真正创建线程之前，先在 UI 中展示一个“临时”线程：

```tsx
stream.submit(
  {
    messages: [
      { type: "human", content: "Hello" },
    ],
  },
  {
    threadId: "temp-thread-id",  // 乐观线程 ID
  }
);
```

当服务器返回真实 `threadId` 时，可以通过 `onThreadId` 进行替换和持久化。

### 缓存线程展示（Cached thread display）

你可以通过 `initialValues` 将已缓存的线程状态传递给 `useStream`，在首次加载时立即展示旧消息，同时后台启动新的流式请求：

```tsx
const cachedState = loadCachedStateSomehow();

const stream = useStream({
  apiUrl: "http://localhost:2024",
  assistantId: "agent",
  initialValues: cachedState,  // 先展示缓存，再等待流式更新
});
```

---

## 分支（Branching）

通过 `setBranch` 和 `experimental_branchTree`，你可以在前端实现类似“对话时间线/树形分支”的体验，从历史中的任意节点开始一个新的对话路径。

（这一部分多与具体 UI 实现相关，参考官方示例进行自定义即可。）

---

## 类型安全流式处理（Type-safe streaming）

你可以结合 TypeScript 的类型系统，为 `useStream` 提供你的状态类型，从而获得端到端的类型安全体验。

### 搭配 `createAgent` 使用（With createAgent）

如果后端是用 `create_agent` 构建的智能体，并且其状态 schema 有确定结构，可以在前端定义对应的 TypeScript 类型，并在 `useStream` 的泛型参数中使用。

### 搭配 `StateGraph` / 注解类型（With StateGraph / Annotation types）

对于 LangGraph 的自定义状态，你可以：
- 在 Python 端通过 TypedDict / dataclass / Annotation 定义状态
- 在前端定义对应的 TypeScript 类型
- 通过 `useStream<StateType>()` 获得类型安全的 `values` / `messages`

### 高级类型配置（Advanced type configuration）

在更复杂的场景（多工具、多节点、多种消息类型）下，可以为消息、工具调用结果、分支树等定义更精细的 TypeScript 类型，以构建强类型的前端交互。

---

## 渲染工具调用（Rendering tool calls）

`useStream` 暴露的 `toolCalls` 和 `getToolCalls` 方法可以帮助你在 UI 中渲染工具调用及其状态（进行中 / 完成 / 错误），例如：

- 在消息列表下方展示“工具调用卡片”
- 为进行中的工具显示 spinner，为完成的工具显示结果摘要

（可参考官方示例中 tool-calling-agent 的前端实现。）

---

## 自定义流式事件（Custom streaming events）

你可以在后端通过工具或节点中的 `writer` 发送自定义事件，在前端通过 `onCustomEvent` 进行处理。

**后端 `agent.py` 示例：**

```python
import asyncio
import time
from langchain import create_agent, tool
from langchain.types import ToolRuntime

@tool
async def analyze_data(data_source: str, *, config: ToolRuntime) -> str:
    """带进度更新地分析数据。"""
    steps = ["Connecting...", "Fetching...", "Processing...", "Done!"]

    for i, step in enumerate(steps):
        # 在执行过程中发出进度事件
        if config.writer:
            config.writer({
                "type": "progress",
                "id": f"analysis-{int(time.time() * 1000)}",
                "message": step,
                "progress": ((i + 1) / len(steps)) * 100,
            })
        await asyncio.sleep(0.5)

    return '{"result": "Analysis complete"}'

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[analyze_data],
)
```

前端可以在 `Chat.tsx` 里通过 `onCustomEvent` 解析这些事件，绘制进度条、状态徽章或文件操作卡片等。

---

## 事件处理（Event handling）

`useStream` 提供了多种回调选项，用于处理不同类型的流式事件。你无需显式配置 stream modes，只需为需要的事件类型传入对应回调：

### 可用回调（Available callbacks）

| 回调名           | 描述                                             | 对应模式   |
| ---------------- | ------------------------------------------------ | ---------- |
| onUpdateEvent    | 每个图步骤后的状态更新事件                      | updates    |
| onCustomEvent    | 来自图的自定义事件（通过 writer 发送）          | custom     |
| onMetadataEvent  | 包含 run 与 thread 元数据的事件                 | metadata   |
| onError          | 流式过程中发生错误时调用                        | -          |
| onFinish         | 流式完成时调用，携带最终状态                    | -          |

---

## 多智能体流式处理（Multi-agent streaming）

在多智能体系统或包含多个节点的图中，可以使用消息元数据来区分每条消息的来源节点。这在多个 LLM 并行运行、且你希望以不同样式展示它们的输出时特别有用。

后端可以通过给不同节点 / 智能体命名，并在前端读取消息元数据中的 `langgraph_node` 或 `lc_agent_name` 来区分来源。前端再根据来源为不同智能体使用不同的颜色、头像或布局。

官方文档中的 parallel-research 示例展示了：
- 三个并行研究智能体（分析型 / 创意型 / 实用型）
- 各自输出以不同风格渲染

---

## 人在回路（Human-in-the-loop）

配合 `human_in_the_loop_middleware`，你可以在：
- 发送邮件
- 删除文件
- 调用潜在危险工具
等操作前插入人工审批。前端通过 `interrupt` 信息渲染一个审批 UI（例如“同意 / 拒绝 / 编辑”按钮），并通过 `submit` 将决策传回图中。

完整示例可参考官方 human-in-the-loop 示例，其中包括：
- 审批卡片
- 决策按钮（approve / reject / edit）
- 审批结果回写到对话流中

---

## 推理模型（Reasoning models）

扩展推理 / 思维链的支持目前仍在实验阶段。不同提供商（OpenAI vs Anthropic）的“推理 token”流式接口略有不同，未来可能会进一步抽象统一。

对于带扩展推理能力的模型（如 OpenAI 的 o1 系列或 Anthropic 的扩展 thinking 模型），推理过程通常嵌入在消息内容中，你可以在前端将其单独提取并以特殊样式展示，例如：
- 折叠的“思考过程”面板
- 与最终回答分区展示

---

## 自定义状态类型（Custom state types）

对于自定义的 LangGraph 应用，你可以将工具调用类型等信息嵌入到状态的 `messages` 或其他字段中，然后在前端定义对应的 TypeScript 类型，通过 `useStream` 的泛型获得类型安全的访问方式。

---

## 自定义传输层（Custom transport）

对于自定义 API 端点或非标准部署，可以通过 `transport` 选项结合 `FetchStreamTransport` 连接任意支持流式的 API。

---

## 相关（Related）

- **Streaming overview** — 服务器端流式处理（智能体端）的详细说明
- **useStream API Reference** — `useStream` 的完整 API 文档
- **Agent Chat UI** — LangGraph 智能体的预构建聊天界面
- **Human-in-the-loop** — 配置人工审查中断的指南
- **Multi-agent systems** — 构建多 LLM 智能体系统的指南

---

*本文档由 LangChain 官方文档翻译而来*

