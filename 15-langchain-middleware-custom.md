## 15. 自定义中间件（Custom middleware）

> 原文链接: https://docs.langchain.com/oss/python/langchain/middleware/custom

通过在智能体执行流程的特定节点实现钩子（hooks），你可以构建自定义中间件，对智能体行为进行精细控制。

---

## 钩子（Hooks）

中间件提供两类钩子来拦截智能体执行：

- **节点式钩子（Node-style hooks）**：在特定执行点顺序运行，适合日志、校验和状态更新。
- **包装式钩子（Wrap-style hooks）**：包裹模型或工具调用，适合重试、缓存、变换等场景。

---

### 节点式钩子（Node-style hooks）

节点式钩子在特定执行点按顺序运行，常用于：
- 记录日志
- 校验请求/响应
- 更新状态

**可用的节点式钩子：**
- `before_agent`：智能体开始执行前触发（每次调用一次）
- `before_model`：每次模型调用前触发
- `after_model`：每次模型响应后触发
- `after_agent`：智能体执行完成后触发（每次调用一次）

#### 示例：使用装饰器

```python
from langchain.agents.middleware import before_model, after_model, AgentState
from langchain.messages import AIMessage
from langgraph.runtime import Runtime
from typing import Any


@before_model(can_jump_to=["end"])
def check_message_limit(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """限制对话消息数量，超过阈值则结束对话。"""
    if len(state["messages"]) >= 50:
        return {
            "messages": [AIMessage("Conversation limit reached.")],
            "jump_to": "end",
        }
    return None


@after_model
def log_response(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """打印模型最新一条响应内容。"""
    print(f"Model returned: {state['messages'][-1].content}")
    return None
```

#### 示例：使用类

```python
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.messages import AIMessage
from langgraph.runtime import Runtime
from typing import Any


class MessageLimitMiddleware(AgentMiddleware):
    def __init__(self, max_messages: int = 50):
        super().__init__()
        self.max_messages = max_messages

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """当消息数量达到上限时结束对话。"""
        if len(state["messages"]) == self.max_messages:
            return {
                "messages": [AIMessage("Conversation limit reached.")],
                "jump_to": "end",
            }
        return None

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """记录最新一条模型输出。"""
        print(f"Model returned: {state['messages'][-1].content}")
        return None
```

---

### 包装式钩子（Wrap-style hooks）

包装式钩子用于拦截执行并控制 handler 何时被调用。适用场景：
- 重试逻辑
- 缓存
- 请求或响应变换

你可以决定 handler：
- 调用 0 次（短路、直接返回）
- 调用 1 次（正常流程）
- 调用多次（重试）

**可用的包装式钩子：**
- `wrap_model_call`：包裹每次模型调用
- `wrap_tool_call`：包裹每次工具调用

#### 示例：使用装饰器实现模型重试

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from typing import Callable


@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """为模型调用添加最多 3 次重试。"""
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"Retry {attempt + 1}/3 after error: {e}")
```

#### 示例：使用类实现模型重试

```python
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from typing import Callable


class RetryMiddleware(AgentMiddleware):
    def __init__(self, max_retries: int = 3):
        super().__init__()
        self.max_retries = max_retries

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """为模型调用添加可配置的重试次数。"""
        for attempt in range(self.max_retries):
            try:
                return handler(request)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                print(f"Retry {attempt + 1}/{self.max_retries} after error: {e}")
```

---

## 创建中间件（Create middleware）

你可以通过两种方式创建中间件：

- **基于装饰器（Decorator-based middleware）**：适合单个钩子、轻量逻辑和快速原型。
- **基于类（Class-based middleware）**：适合多个钩子、复杂配置及可复用组件。

---

### 基于装饰器的中间件（Decorator-based middleware）

适合只需要单个钩子的场景，使用装饰器包装独立函数。

**可用装饰器：**

- 节点式：
  - `@before_agent`
  - `@before_model`
  - `@after_model`
  - `@after_agent`
- 包装式：
  - `@wrap_model_call`
  - `@wrap_tool_call`
- 便捷装饰器：
  - `@dynamic_prompt`：用于动态生成系统提示（system prompt）

#### 示例

```python
from langchain.agents.middleware import (
    before_model,
    wrap_model_call,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain.agents import create_agent
from langgraph.runtime import Runtime
from typing import Any, Callable


@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    """在调用模型前记录消息数量。"""
    print(f"About to call model with {len(state['messages'])} messages")
    return None


@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """为模型调用添加简单的 3 次重试逻辑。"""
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"Retry {attempt + 1}/3 after error: {e}")


agent = create_agent(
    model="gpt-4o",
    middleware=[log_before_model, retry_model],
    tools=[...],
)
```

**适用场景：**
- 只需一个钩子
- 不需要复杂配置
- 快速试验 / 原型开发

---

### 基于类的中间件（Class-based middleware）

对于需要多个钩子或复杂配置的场景，使用继承自 `AgentMiddleware` 的类更合适。你可以在同一个类中实现多个钩子，甚至为同一个钩子提供同步和异步版本。

#### 示例

```python
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langgraph.runtime import Runtime
from typing import Any, Callable


class LoggingMiddleware(AgentMiddleware):
    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """模型调用前记录消息数量。"""
        print(f"About to call model with {len(state['messages'])} messages")
        return None

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        """模型调用后记录最新输出。"""
        print(f"Model returned: {state['messages'][-1].content}")
        return None


agent = create_agent(
    model="gpt-4o",
    middleware=[LoggingMiddleware()],
    tools=[...],
)
```

**适用场景：**
- 需要为同一中间件定义多个钩子
- 需要同时支持 sync / async 版本
- 需要复杂配置（阈值、自定义模型等）
- 希望在多个项目间复用中间件

---

## 自定义状态模式（Custom state schema）

中间件可以扩展智能体的状态，添加自定义字段，这允许你：

- **跨执行跟踪状态**：维护计数器、标志或其他在整个执行期间持久存在的值；
- **在钩子之间共享数据**：例如从 `before_model` 向 `after_model` 传递信息；
- **实现横切关注点**：如限流、使用量统计、用户上下文或审计日志；
- **基于累积状态做决策**：决定是否继续执行、跳转到其他节点或修改请求。

在 Python 端通常通过扩展 `AgentState`（TypedDict）来定义自定义状态结构，并在 `create_agent` 中通过 `state_schema` 传入。然后在中间件钩子中使用 `state["your_field"]` 即可读写这些字段。

---

## 执行顺序（Execution order）

当你注册多个中间件时：
- 节点式钩子会按中间件在列表中的顺序依次执行；
- 包装式钩子则类似“洋葱模型”，后注册的在内层，先注册的在外层包裹。

设计中间件顺序时，可以考虑：
- 日志 / 追踪类中间件放在外层；
- 重试 / 回退策略中间件包裹在更接近模型 / 工具的一层；
- 安全 / Guardrails 中间件尽量靠近实际执行点。

---

## Agent 跳转（Agent jumps）

节点式钩子可以通过返回包含 `"jump_to"` 字段的更新，让智能体跳转到特定节点（例如 `"end"`）。这常用于：
- 在满足某些条件时提前结束对话；
- 根据状态在不同子图 / 节点之间路由；
- 实现自定义的控制流。

示例见前面的 `check_message_limit` / `MessageLimitMiddleware`。

---

## 最佳实践（Best practices）

- 将**业务无关的横切逻辑**（日志、限流、监控）放到中间件中，不要写死在业务代码里。
- 对常用模式（例如重试、动态模型选择、工具监控）优先考虑复用官方或自封装中间件。
- 使用类中间件来封装可复用的、可配置的逻辑，并在多个项目中共享。
- 在修改系统消息、状态或工具列表时，优先使用 `ModelRequest.override(...)`、`state` 和 `runtime` 提供的标准接口。

---

## 示例（Examples）

### 动态模型选择（Dynamic model selection）

根据请求的复杂度或对话长度动态选择模型：

#### 装饰器写法

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain.chat_models import init_chat_model
from typing import Callable


complex_model = init_chat_model("gpt-4o")
simple_model = init_chat_model("gpt-4o-mini")


@wrap_model_call
def dynamic_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """根据对话长度选择不同模型。"""
    if len(request.messages) > 10:
        model = complex_model
    else:
        model = simple_model
    return handler(request.override(model=model))
```

#### 类写法

```python
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.chat_models import init_chat_model
from typing import Callable


complex_model = init_chat_model("gpt-4o")
simple_model = init_chat_model("gpt-4o-mini")


class DynamicModelMiddleware(AgentMiddleware):
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """根据对话长度选择不同模型。"""
        if len(request.messages) > 10:
            model = complex_model
        else:
            model = simple_model
        return handler(request.override(model=model))
```

---

### 工具调用监控（Tool call monitoring）

#### 装饰器写法

```python
from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain.messages import ToolMessage
from langgraph.types import Command
from typing import Callable


@wrap_tool_call
def monitor_tool(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """在工具执行前后打印调用信息。"""
    print(f"Executing tool: {request.tool_call['name']}")
    print(f"Arguments: {request.tool_call['args']}")
    try:
        result = handler(request)
        print("Tool completed successfully")
        return result
    except Exception as e:
        print(f"Tool failed: {e}")
        raise
```

#### 类写法

```python
from langchain.tools.tool_node import ToolCallRequest
from langchain.agents.middleware import AgentMiddleware
from langchain.messages import ToolMessage
from langgraph.types import Command
from typing import Callable


class ToolMonitoringMiddleware(AgentMiddleware):
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """监控工具调用输入与结果。"""
        print(f"Executing tool: {request.tool_call['name']}")
        print(f"Arguments: {request.tool_call['args']}")
        try:
            result = handler(request)
            print("Tool completed successfully")
            return result
        except Exception as e:
            print(f"Tool failed: {e}")
            raise
```

---

### 动态选择工具（Dynamically selecting tools）

在运行时选择与当前上下文最相关的一小部分工具，以提升性能和准确性：

- **更短的提示词**：减少暴露给模型的工具数量；
- **更高的准确率**：从更小的候选集中选择；
- **权限控制**：根据用户权限动态过滤工具。

#### 装饰器写法

```python
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from typing import Callable


@wrap_model_call
def select_tools(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """根据状态/上下文动态筛选工具。"""
    relevant_tools = select_relevant_tools(request.state, request.runtime)
    return handler(request.override(tools=relevant_tools))


agent = create_agent(
    model="gpt-4o",
    tools=all_tools,            # 所有工具预注册
    middleware=[select_tools],  # 由中间件动态裁剪工具集
)
```

#### 类写法

```python
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from typing import Callable


class ToolSelectorMiddleware(AgentMiddleware):
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """根据状态/上下文动态筛选工具。"""
        relevant_tools = select_relevant_tools(request.state, request.runtime)
        return handler(request.override(tools=relevant_tools))


agent = create_agent(
    model="gpt-4o",
    tools=all_tools,
    middleware=[ToolSelectorMiddleware()],
)
```

---

### 处理系统消息（Working with system messages）

可以在中间件中通过 `ModelRequest.system_message` 字段修改系统消息。该字段始终是一个 `SystemMessage` 对象（即使创建智能体时使用的是字符串形式的 `system_prompt`）。

#### 示例：在 system message 中追加上下文

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain.messages import SystemMessage
from typing import Callable


@wrap_model_call
def add_context(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """在系统消息中追加额外文本上下文。"""
    # 始终使用 content_blocks 进行操作
    new_content = list(request.system_message.content_blocks) + [
        {"type": "text", "text": "Additional context."}
    ]
    new_system_message = SystemMessage(content=new_content)
    return handler(request.override(system_message=new_system_message))
```

#### 示例：配合 Anthropic 使用缓存控制（cache control）

对于 Anthropic 模型，可以通过结构化内容块与 `cache_control` 指令对大型系统提示进行缓存：

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain.messages import SystemMessage
from typing import Callable


@wrap_model_call
def add_cached_context(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """将可缓存的大文档添加到系统消息中。"""
    new_content = list(request.system_message.content_blocks) + [
        {
            "type": "text",
            "text": "Here is a large document to analyze:\n\n<document>...</document>",
            "cache_control": {"type": "ephemeral"},  # 此内容将被缓存
        }
    ]

    new_system_message = SystemMessage(content=new_content)
    return handler(request.override(system_message=new_system_message))
```

> 注意：
> - `ModelRequest.system_message` 总是 `SystemMessage` 对象；
> - 使用 `SystemMessage.content_blocks` 以块列表形式操作内容；
> - 修改系统消息时应基于现有 `content_blocks` 追加，而非完全覆盖，除非你确实想替换全部内容；
> - 对于复杂缓存控制场景，也可以直接将 `SystemMessage` 实例传给 `create_agent` 的 `system_prompt` 参数。

---

## 更多资源（Additional resources）

- **Middleware API reference** — 中间件完整 API 参考
- **Built-in middleware** — LangChain 提供的内置中间件列表与示例
- **Testing agents** — 使用 LangSmith 对智能体进行测试与评估

---

*本文档由 LangChain 官方文档翻译而来*
