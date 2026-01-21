## 12. 结构化输出（Structured output）

> 原文链接: https://docs.langchain.com/oss/python/langchain/structured-output

结构化输出允许智能体以特定的、可预测的格式返回数据。相比解析自然语言响应，你可以直接得到 JSON 对象、Pydantic 模型或 dataclass 这样的结构化数据，供应用程序直接使用。

LangChain 的 `create_agent` 会自动处理结构化输出：
- 用户指定期望的结构化输出 schema；
- 当模型生成结构化数据时，LangChain 会捕获并校验；
- 校验通过后会放在智能体状态中的 `"structured_response"` 键下返回。

```python
def create_agent(
    ...
    response_format: Union[
        ToolStrategy[StructuredResponseT],
        ProviderStrategy[StructuredResponseT],
        type[StructuredResponseT],
        None,
    ]
```

---

## 响应格式（Response format）

使用 `response_format` 来控制智能体如何返回结构化数据：

- **`ToolStrategy[StructuredResponseT]`**：使用工具调用来实现结构化输出
- **`ProviderStrategy[StructuredResponseT]`**：使用模型提供商的原生结构化输出能力
- **`type[StructuredResponseT]`**：仅传入 schema 类型，由 LangChain 根据模型能力自动选择最优策略
- **`None`**：不显式请求结构化输出

当直接提供 schema 类型时，LangChain 会自动选择：

- 如果所选模型 / 提供商支持原生结构化输出（如 OpenAI、Anthropic（Claude）、xAI（Grok）），则使用 `ProviderStrategy`；
- 否则对其他模型使用 `ToolStrategy`。

在 `langchain>=1.1` 时，是否支持原生结构化输出会从模型的 `profile` 数据中动态读取。如果没有 profile 数据，你可以自定义 profile 或手动指定：

```python
custom_profile = {
    "structured_output": True,
    # ...
}
model = init_chat_model("...", profile=custom_profile)
```

如果同时指定了 tools，则模型必须支持“工具 + 结构化输出”同时使用。

最终的结构化结果会放在智能体最终状态中的 `structured_response` 键下。

---

## Provider 策略（Provider strategy）

某些模型提供商在其 API 中原生支持结构化输出（如 OpenAI、xAI（Grok）、Gemini、Anthropic（Claude））。在这些场景中，优先使用 provider 原生结构化输出通常更可靠。

使用此策略时，可以配置 `ProviderStrategy`：

```python
class ProviderStrategy(Generic[SchemaT]):
    schema: type[SchemaT]
    strict: bool | None = None
```

`strict` 参数需要 `langchain>=1.2`。

- **schema（必填）**
  - 定义结构化输出格式的 schema。
  - 支持：
    - **Pydantic 模型**：`BaseModel` 子类，支持字段校验。返回验证后的 Pydantic 实例。
    - **dataclass**：带类型注解的 Python dataclass。返回字典。
    - **TypedDict**：类型化字典类。返回字典。
    - **JSON Schema**：JSON schema 形式的字典。返回字典。

- **strict（可选）**
  - 是否启用严格 schema 约束。
  - 一些提供商（如 OpenAI、xAI）支持。
  - 默认为 `None`（不启用）。

当你将 schema 类型直接传给 `create_agent.response_format` 时，如果模型支持原生结构化输出，LangChain 会自动使用 `ProviderStrategy`：

**Pydantic 模型示例：**

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent


class ContactInfo(BaseModel):
    """人的联系信息。"""
    name: str = Field(description="此人的姓名")
    email: str = Field(description="邮箱地址")
    phone: str = Field(description="电话号码")


agent = create_agent(
    model="gpt-5",
    response_format=ContactInfo,  # 自动选择 ProviderStrategy
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Extract contact info from: John Doe, john@example.com, (555) 123-4567"}]
})

print(result["structured_response"])
# ContactInfo(name='John Doe', email='john@example.com', phone='(555) 123-4567')
```

当提供商原生支持结构化输出时，写 `response_format=ProductReview` 等价于 `response_format=ProviderStrategy(ProductReview)`。若模型不支持原生结构化输出，智能体则会回退到“工具调用策略（ToolStrategy）”。

---

## 工具调用策略（Tool calling strategy）

对于不支持原生结构化输出的模型，LangChain 会使用工具调用来实现结构化输出。这适用于所有支持工具调用的模型（大部分现代模型）。

配置 `ToolStrategy` 示例：

```python
class ToolStrategy(Generic[SchemaT]):
    schema: type[SchemaT]
    tool_message_content: str | None
    handle_errors: Union[
        bool,
        str,
        type[Exception],
        tuple[type[Exception], ...],
        Callable[[Exception], str],
    ]
```

- **schema（必填）**
  - 定义结构化输出格式的 schema。
  - 支持：
    - **Pydantic 模型**：`BaseModel` 子类，返回验证后的 Pydantic 实例；
    - **dataclass**：返回字典；
    - **TypedDict**：返回字典；
    - **JSON Schema**：返回字典；
    - **联合类型（Union）**：多个 schema 备选，模型会根据上下文选择最合适的一个。

- **tool_message_content（可选）**
  - 当生成结构化输出时，在对话历史中的工具消息内容。
  - 如果不提供，默认会包含显示结构化响应数据的消息。

- **handle_errors（可选）**
  - 用于处理结构化输出校验失败的错误策略，默认为 `True`。
  - 取值含义：
    - `True`：捕获所有错误，使用默认错误模板进行重试提示；
    - `str`：捕获所有错误，使用此自定义消息作为错误提示；
    - `type[Exception]`：仅捕获这种异常类型，其余异常直接抛出；
    - `tuple[type[Exception], ...]`：仅捕获指定多种异常类型；
    - `Callable[[Exception], str]`：自定义错误处理函数，返回要发送给模型的错误消息；
    - `False`：不做重试，所有异常直接向外抛出。

**Pydantic 模型示例：**

```python
from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


class ProductReview(BaseModel):
    """对产品评论的分析结果。"""
    rating: int | None = Field(description="产品评分", ge=1, le=5)
    sentiment: Literal["positive", "negative"] = Field(description="评论情感")
    key_points: list[str] = Field(description="评论的关键点。小写、1-3 个词。")


agent = create_agent(
    model="gpt-5",
    tools=tools,
    response_format=ToolStrategy(ProductReview),
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Analyze this review: 'Great product: 5 out of 5 stars. Fast shipping, but expensive'"}]
})

result["structured_response"]
# ProductReview(rating=5, sentiment='positive', key_points=['fast shipping', 'expensive'])
```

---

### 自定义工具消息内容（Custom tool message content）

`tool_message_content` 参数允许你自定义在对话历史中显示的工具消息内容，当结构化输出生成时会使用该内容：

```python
from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


class MeetingAction(BaseModel):
    """从会议记录中提取的行动项。"""
    task: str = Field(description="需要完成的具体任务")
    assignee: str = Field(description="负责该任务的人")
    priority: Literal["low", "medium", "high"] = Field(description="优先级")


agent = create_agent(
    model="gpt-5",
    tools=[],
    response_format=ToolStrategy(
        schema=MeetingAction,
        tool_message_content="Action item captured and added to meeting notes!",  # 自定义工具消息内容
    ),
)

agent.invoke({
    "messages": [{"role": "user", "content": "From our meeting: Sarah needs to update the project timeline as soon as possible"}]
})
```

生成的对话片段示例：

```text
================================ Human Message =================================

From our meeting: Sarah needs to update the project timeline as soon as possible
================================== Ai Message ==================================
Tool Calls:
  MeetingAction (call_1)
 Call ID: call_1
  Args:
    task: Update the project timeline
    assignee: Sarah
    priority: high
================================= Tool Message =================================
Name: MeetingAction

Action item captured and added to meeting notes!
```

如果不设置 `tool_message_content`，最终的 ToolMessage 会是类似：

```text
================================= Tool Message =================================
Name: MeetingAction

Returning structured response: {'task': 'update the project timeline', 'assignee': 'Sarah', 'priority': 'high'}
```

---

## 错误处理（Error handling）

使用工具调用生成结构化输出时，模型可能会出错。LangChain 提供了智能重试机制来自动处理这些错误。

### 多个结构化输出错误（Multiple structured outputs error）

当模型错误地调用了多个结构化输出工具时，智能体会在 ToolMessage 中给出错误反馈，并提示模型重试：

```python
from pydantic import BaseModel, Field
from typing import Union
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


class ContactInfo(BaseModel):
    name: str = Field(description="人的姓名")
    email: str = Field(description="邮箱地址")


class EventDetails(BaseModel):
    event_name: str = Field(description="事件名称")
    date: str = Field(description="事件日期")


agent = create_agent(
    model="gpt-5",
    tools=[],
    response_format=ToolStrategy(Union[ContactInfo, EventDetails]),  # 默认 handle_errors=True
)

agent.invoke({
    "messages": [{"role": "user", "content": "Extract info: John Doe (john@example.com) is organizing Tech Conference on March 15th"}]
})
```

当模型第一次错误地返回两个结构化输出时，对话片段类似：

```text
================================ Human Message =================================

Extract info: John Doe (john@example.com) is organizing Tech Conference on March 15th
================================== Ai Message ==================================
Tool Calls:
  ContactInfo (call_1)
 Call ID: call_1
  Args:
    name: John Doe
    email: john@example.com
  EventDetails (call_2)
 Call ID: call_2
  Args:
    event_name: Tech Conference
    date: March 15th
================================= Tool Message =================================
Name: ContactInfo

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventDetails) when only one is expected.
 Please fix your mistakes.
================================= Tool Message =================================
Name: EventDetails

Error: Model incorrectly returned multiple structured responses (ContactInfo, EventDetails) when only one is expected.
 Please fix your mistakes.
================================== Ai Message ==================================
Tool Calls:
  ContactInfo (call_3)
 Call ID: call_3
  Args:
    name: John Doe
    email: john@example.com
================================= Tool Message =================================
Name: ContactInfo

Returning structured response: {'name': 'John Doe', 'email': 'john@example.com'}
```

### Schema 校验错误（Schema validation error）

当结构化输出不符合预期 schema 时，智能体会给出详细的错误反馈并重试：

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy


class ProductRating(BaseModel):
    rating: int | None = Field(description="评分 1-5", ge=1, le=5)
    comment: str = Field(description="评论内容")


agent = create_agent(
    model="gpt-5",
    tools=[],
    response_format=ToolStrategy(ProductRating),  # 默认 handle_errors=True
    system_prompt="You are a helpful assistant that parses product reviews. Do not make any field or value up.",
)

agent.invoke({
    "messages": [{"role": "user", "content": "Parse this: Amazing product, 10/10!"}]
})
```

首次错误返回后的对话片段：

```text
================================ Human Message =================================

Parse this: Amazing product, 10/10!
================================== Ai Message ==================================
Tool Calls:
  ProductRating (call_1)
 Call ID: call_1
  Args:
    rating: 10
    comment: Amazing product
================================= Tool Message =================================
Name: ProductRating

Error: Failed to parse structured output for tool 'ProductRating': 1 validation error for ProductRating.rating
  Input should be less than or equal to 5 [type=less_than_equal, input_value=10, input_type=int].
 Please fix your mistakes.
================================== Ai Message ==================================
Tool Calls:
  ProductRating (call_2)
 Call ID: call_2
  Args:
    rating: 5
    comment: Amazing product
================================= Tool Message =================================
Name: ProductRating

Returning structured response: {'rating': 5, 'comment': 'Amazing product'}
```

---

## 错误处理策略（Error handling strategies）

你可以通过 `handle_errors` 参数自定义错误处理行为：

### 自定义错误消息（Custom error message）

```python
ToolStrategy(
    schema=ProductRating,
    handle_errors="Please provide a valid rating between 1-5 and include a comment.",
)
```

如果 `handle_errors` 是字符串，智能体会**始终**用这段固定的 ToolMessage 引导模型重试：

```text
================================= Tool Message =================================
Name: ProductRating

Please provide a valid rating between 1-5 and include a comment.
```

### 只处理特定异常（Handle specific exceptions only）

```python
ToolStrategy(
    schema=ProductRating,
    handle_errors=ValueError,  # 仅在 ValueError 时重试，其他异常直接抛出
)
```

如果 `handle_errors` 是某个异常类型，则只有在该异常被抛出时才会重试（并使用默认错误消息）；其他异常会被直接抛出。

### 处理多种异常类型（Handle multiple exception types）

```python
ToolStrategy(
    schema=ProductRating,
    handle_errors=(ValueError, TypeError),  # 在 ValueError 或 TypeError 时重试
)
```

如果 `handle_errors` 是异常类型元组，则仅在抛出的异常属于其中任一种时才会重试，其余异常直接抛出。

### 自定义错误处理函数（Custom error handler function）

```python
from typing import Union
from langchain.agents.structured_output import (
    StructuredOutputValidationError,
    MultipleStructuredOutputsError,
)


def custom_error_handler(error: Exception) -> str:
    """根据错误类型返回不同的提示内容。"""
    if isinstance(error, StructuredOutputValidationError):
        return "There was an issue with the format. Try again."
    elif isinstance(error, MultipleStructuredOutputsError):
        return "Multiple structured outputs were returned. Pick the most relevant one."
    else:
        return f"Error: {str(error)}"


agent = create_agent(
    model="gpt-5",
    tools=[],
    response_format=ToolStrategy(
        schema=Union[ContactInfo, EventDetails],
        handle_errors=custom_error_handler,
    ),
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "Extract info: John Doe (john@example.com) is organizing Tech Conference on March 15th"}]
})

for msg in result["messages"]:
    # 如果是 ToolMessage 对象
    if type(msg).__name__ == "ToolMessage":
        print(msg.content)
    # 如果是字典，或你想要一个兜底处理
    elif isinstance(msg, dict) and msg.get("tool_call_id"):
        print(msg["content"])
```

对于 `StructuredOutputValidationError`：

```text
================================= Tool Message =================================
Name: ToolStrategy

There was an issue with the format. Try again.
```

对于 `MultipleStructuredOutputsError`：

```text
================================= Tool Message =================================
Name: ToolStrategy

Multiple structured outputs were returned. Pick the most relevant one.
```

其他错误：

```text
================================= Tool Message =================================
Name: ToolStrategy

Error: <error message>
```

### 关闭错误处理（No error handling）

```python
response_format = ToolStrategy(
    schema=ProductRating,
    handle_errors=False,  # 所有错误直接抛出
)
```

此时，结构化输出相关的所有异常都会直接抛出给调用方，你可以在应用层自行捕获并处理。

---

*本文档由 LangChain 官方文档翻译而来*
