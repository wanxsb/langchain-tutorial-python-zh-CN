## 29. 测试（Test）

> 原文链接: https://docs.langchain.com/oss/python/langchain/test

智能体应用让 LLM 自行决定下一步以解决问题。这种灵活性很强，但模型的“黑盒”特性使得很难预测对智能体某一部分的修改会如何影响其他部分。要构建生产就绪的智能体，充分的测试至关重要。

测试智能体主要有两种方式：

- **单元测试（Unit tests）**：
  - 使用内存假对象（in-memory fakes）隔离测试智能体的小型、确定性片段；
  - 可以快速、确定性地断言精确行为。
- **集成测试（Integration tests）**：
  - 使用真实网络调用测试智能体，确认组件协同工作、凭证与 schema 匹配、延迟可接受。

智能体应用往往更依赖集成测试，因为它们：
- 将多个组件串联在一起；
- 必须处理因 LLM 的非确定性特性带来的“不稳定性（flakiness）”。

---

## 单元测试（Unit testing）

### 模拟聊天模型（Mocking chat model）

对于不需要 API 调用的逻辑，可以使用内存存根（in-memory stub）来模拟响应。LangChain 提供 `GenericFakeChatModel` 用于模拟文本响应：

- 它接受一个响应迭代器（`AIMessage` 或字符串）；
- 每次调用返回一个响应；
- 支持常规调用和流式调用。

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

model = GenericFakeChatModel(messages=iter([
    AIMessage(content="", tool_calls=[ToolCall(name="foo", args={"bar": "baz"}, id="call_1")]),
    "bar"
]))

model.invoke("hello")
# AIMessage(content='', ..., tool_calls=[{'name': 'foo', 'args': {'bar': 'baz'}, 'id': 'call_1', 'type': 'tool_call'}])
```

如果再次调用模型，它会返回迭代器中的下一个项：

```python
model.invoke("hello, again!")
# AIMessage(content='bar', ...)
```

### InMemorySaver checkpointer

要在测试中启用持久化，可以使用 `InMemorySaver` checkpointer。这允许你模拟多轮对话，以测试依赖状态的行为：

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model,
    tools=[],
    checkpointer=InMemorySaver()
)

# 第一次调用
agent.invoke(HumanMessage(content="I live in Sydney, Australia."))

# 第二次调用：第一条消息已持久化（悉尼位置），因此模型返回 GMT+10 时间
agent.invoke(HumanMessage(content="What's my local time?"))
```

---

## 集成测试（Integration testing）

许多智能体行为只有在使用真实 LLM 时才会出现，例如：
- 智能体决定调用哪个工具；
- 如何格式化响应；
- 提示词修改是否影响整个执行轨迹。

LangChain 的 `agentevals` 包提供了专门用于测试智能体轨迹（trajectory）的评估器（evaluators）。AgentEvals 让你可以轻松评估智能体的轨迹（消息的精确序列，包括工具调用），通过以下两种方式：

- **Trajectory match（轨迹匹配）**：
  - 为给定输入硬编码一个参考轨迹，并通过逐步比较验证运行结果。
  - 适合测试明确定义的工作流，你已知预期行为。
  - 当你对应该调用哪些工具以及调用顺序有特定期望时使用。
  - 这种方法是确定性的、快速且成本低，因为它不需要额外的 LLM 调用。

- **LLM-as-judge（LLM 作为评判者）**：
  - 使用 LLM 定性验证智能体的执行轨迹。
  - “评判者”LLM 根据提示词标准（可包含参考轨迹）审查智能体的决策。
  - 更灵活，可以评估效率、适当性等细微方面，但需要 LLM 调用且确定性较低。
  - 当你想评估智能体轨迹的整体质量和合理性，而不需要严格的工具调用或顺序要求时使用。

### 安装 AgentEvals（Installing AgentEvals）

```bash
pip install agentevals
```

或者，直接克隆 AgentEvals 仓库。

### 轨迹匹配评估器（Trajectory match evaluator）

AgentEvals 提供 `create_trajectory_match_evaluator` 函数，将智能体的轨迹与参考轨迹进行匹配。有四种模式可选：

| 模式        | 描述                                           | 用例                                                           |
| ----------- | ---------------------------------------------- | -------------------------------------------------------------- |
| strict      | 消息和工具调用按相同顺序精确匹配               | 测试特定序列（例如，授权前先查找策略）                         |
| unordered   | 允许相同工具调用以任意顺序出现                 | 验证信息检索（当顺序不重要时）                                 |
| subset      | 智能体只调用参考中的工具（不允许额外工具）     | 确保智能体不超过预期范围                                       |
| superset    | 智能体至少调用参考中的工具（允许额外工具）     | 验证至少执行了所需的最小操作                                   |

#### 严格匹配（Strict match）

`strict` 模式确保轨迹包含相同顺序的相同消息和工具调用，但允许消息内容有差异。这在需要强制执行特定操作序列时很有用，例如要求在授权操作前先查找策略。

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage, AIMessage, ToolMessage
from agentevals.trajectory.match import create_trajectory_match_evaluator


@tool
def get_weather(city: str):
    """Get weather information for a city."""
    return f"It's 75 degrees and sunny in {city}."


agent = create_agent("gpt-4o", tools=[get_weather])

evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="strict",
)


def test_weather_tool_called_strict():
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather in San Francisco?")]
    })

    reference_trajectory = [
        HumanMessage(content="What's the weather in San Francisco?"),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "get_weather", "args": {"city": "San Francisco"}}
        ]),
        ToolMessage(content="It's 75 degrees and sunny in San Francisco.", tool_call_id="call_1"),
        AIMessage(content="The weather in San Francisco is 75 degrees and sunny."),
    ]

    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory
    )
    # {
    #     'key': 'trajectory_strict_match',
    #     'score': True,
    #     'comment': None,
    # }
    assert evaluation["score"] is True
```

#### 无序匹配（Unordered match）

`unordered` 模式允许相同工具调用以任意顺序出现，这在你想验证是否检索了特定信息但不关心顺序时很有用。例如，智能体可能需要同时检查城市的天气和活动，但顺序不重要。

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage, AIMessage, ToolMessage
from agentevals.trajectory.match import create_trajectory_match_evaluator


@tool
def get_weather(city: str):
    """Get weather information for a city."""
    return f"It's 75 degrees and sunny in {city}."


@tool
def get_events(city: str):
    """Get events happening in a city."""
    return f"Concert at the park in {city} tonight."


agent = create_agent("gpt-4o", tools=[get_weather, get_events])

evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="unordered",
)


def test_weather_and_events_unordered():
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather and events in Boston?")]
    })

    reference_trajectory = [
        HumanMessage(content="What's the weather and events in Boston?"),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "get_weather", "args": {"city": "Boston"}},
            {"id": "call_2", "name": "get_events", "args": {"city": "Boston"}},
        ]),
        ToolMessage(content="It's 75 degrees and sunny in Boston.", tool_call_id="call_1"),
        ToolMessage(content="Concert at the park in Boston tonight.", tool_call_id="call_2"),
        AIMessage(content="The weather in Boston is 75 degrees and sunny. There's a concert at the park tonight."),
    ]

    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory,
    )
    # {
    #     'key': 'trajectory_unordered_match',
    #     'score': True,
    #     'comment': None,
    # }
    assert evaluation["score"] is True
```

#### 子集匹配（Subset match）

`subset` 模式确保智能体只调用参考轨迹中的工具，不允许额外工具。这在你想确保智能体不超过预期范围时很有用。

```python
evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="subset",
)
```

#### 超集匹配（Superset match）

`superset` 模式允许智能体调用参考轨迹中的工具以及额外工具。这在你想验证至少执行了所需的最小操作时很有用。

```python
evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="superset",
)


def test_weather_superset():
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather in Boston?")]
    })

    reference_trajectory = [
        HumanMessage(content="What's the weather in Boston?"),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "get_weather", "args": {"city": "Boston"}}
        ]),
        ToolMessage(content="It's 75 degrees and sunny in Boston.", tool_call_id="call_1"),
        AIMessage(content="The weather in Boston is 75 degrees and sunny."),
    ]

    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory,
    )
    # {
    #     'key': 'trajectory_superset_match',
    #     'score': True,
    #     'comment': None,
    # }
    assert evaluation["score"] is True
```

你还可以设置 `tool_args_match_mode` 属性和/或 `tool_args_match_overrides` 来自定义评估器如何考虑实际轨迹与参考轨迹中工具调用之间的相等性。默认情况下，只有对同一工具使用相同参数的工具调用才被视为相等。更多细节请访问仓库。

### LLM-as-Judge 评估器（LLM-as-Judge evaluator）

你也可以使用 LLM 通过 `create_trajectory_llm_as_judge` 函数评估智能体的执行路径。与轨迹匹配评估器不同，它不需要参考轨迹，但如果可用也可以提供。

#### 无参考轨迹（Without reference trajectory）

```python
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.messages import HumanMessage, AIMessage, ToolMessage
from agentevals.trajectory.llm import create_trajectory_llm_as_judge, TRAJECTORY_ACCURACY_PROMPT


@tool
def get_weather(city: str):
    """Get weather information for a city."""
    return f"It's 75 degrees and sunny in {city}."


agent = create_agent("gpt-4o", tools=[get_weather])

evaluator = create_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT,
)


def test_trajectory_quality():
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather in Seattle?")]
    })

    evaluation = evaluator(
        outputs=result["messages"],
    )
    # {
    #     'key': 'trajectory_accuracy',
    #     'score': True,
    #     'comment': 'The provided agent trajectory is reasonable...'
    # }
    assert evaluation["score"] is True
```

#### 带参考轨迹（With reference trajectory）

如果你有参考轨迹，可以在提示词中添加额外变量并传入参考轨迹。下面我们使用预构建的 `TRAJECTORY_ACCURACY_PROMPT_WITH_REFERENCE` 提示词，并配置 `reference_outputs` 变量：

```python
evaluator = create_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT_WITH_REFERENCE,
)
evaluation = evaluator(
    outputs=result["messages"],
    reference_outputs=reference_trajectory,
)
```

关于如何让 LLM 评估轨迹的更多可配置性，请访问仓库。

### 异步支持（Async support）

所有 `agentevals` 评估器都支持 Python asyncio。对于使用工厂函数的评估器，异步版本通过在函数名中的 `create_` 后添加 `async` 来提供。

```python
from agentevals.trajectory.llm import create_async_trajectory_llm_as_judge, TRAJECTORY_ACCURACY_PROMPT
from agentevals.trajectory.match import create_async_trajectory_match_evaluator

async_judge = create_async_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT,
)

async_evaluator = create_async_trajectory_match_evaluator(
    trajectory_match_mode="strict",
)


async def test_async_evaluation():
    result = await agent.ainvoke({
        "messages": [HumanMessage(content="What's the weather?")]
    })

    evaluation = await async_judge(outputs=result["messages"])
    assert evaluation["score"] is True
```

---

## LangSmith 集成（LangSmith integration）

为了跟踪实验随时间的变化，你可以将评估器结果记录到 LangSmith，这是一个用于构建生产级 LLM 应用的平台，包括追踪、评估和实验工具。

首先，通过设置所需的环境变量来设置 LangSmith：

```bash
export LANGSMITH_API_KEY="your_langsmith_api_key"
export LANGSMITH_TRACING="true"
```

LangSmith 提供两种主要方法来运行评估：pytest 集成和 `evaluate` 函数。

### 使用 pytest 集成（Using pytest integration）

```python
import pytest
from langsmith import testing as t
from agentevals.trajectory.llm import create_trajectory_llm_as_judge, TRAJECTORY_ACCURACY_PROMPT

trajectory_evaluator = create_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT,
)


@pytest.mark.langsmith
def test_trajectory_accuracy():
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather in SF?")]
    })

    reference_trajectory = [
        HumanMessage(content="What's the weather in SF?"),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "get_weather", "args": {"city": "SF"}},
        ]),
        ToolMessage(content="It's 75 degrees and sunny in SF.", tool_call_id="call_1"),
        AIMessage(content="The weather in SF is 75 degrees and sunny."),
    ]

    # 将输入、输出和参考输出记录到 LangSmith
    t.log_inputs({})
    t.log_outputs({"messages": result["messages"]})
    t.log_reference_outputs({"messages": reference_trajectory})

    trajectory_evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory
    )
```

使用 pytest 运行评估：

```bash
pytest test_trajectory.py --langsmith-output
```

结果将自动记录到 LangSmith。

### 使用 evaluate 函数（Using the evaluate function）

或者，你可以在 LangSmith 中创建数据集并使用 `evaluate` 函数：

```python
from langsmith import Client
from agentevals.trajectory.llm import create_trajectory_llm_as_judge, TRAJECTORY_ACCURACY_PROMPT

client = Client()

trajectory_evaluator = create_trajectory_llm_as_judge(
    model="openai:o3-mini",
    prompt=TRAJECTORY_ACCURACY_PROMPT,
)


def run_agent(inputs):
    """返回轨迹消息的智能体函数。"""
    return agent.invoke(inputs)["messages"]


experiment_results = client.evaluate(
    run_agent,
    data="your_dataset_name",
    evaluators=[trajectory_evaluator]
)
```

结果将自动记录到 LangSmith。

要了解更多关于评估智能体的信息，请参阅 LangSmith 文档。

---

## 记录与重放 HTTP 调用（Recording & replaying HTTP calls）

调用真实 LLM API 的集成测试可能很慢且昂贵，尤其是在 CI/CD 管道中频繁运行时。建议使用库来记录 HTTP 请求和响应，然后在后续运行中重放它们，而无需进行实际网络调用。

你可以使用 `vcrpy` 来实现这一点。如果使用 `pytest`，`pytest-recording` 插件提供了一种简单的方法，只需最少的配置即可启用此功能。

请求/响应记录在 cassettes 中，然后在后续运行中用于模拟真实网络调用。

设置 `conftest.py` 文件以从 cassettes 中过滤敏感信息：

**conftest.py**

```python
import pytest


@pytest.fixture(scope="session")
def vcr_config():
    return {
        "filter_headers": [
            ("authorization", "XXXX"),
            ("x-api-key", "XXXX"),
            # ... 其他你想屏蔽的请求头
        ],
        "filter_query_parameters": [
            ("api_key", "XXXX"),
            ("key", "XXXX"),
        ],
    }
```

然后配置项目以识别 `vcr` 标记：

**pytest.ini** 或 **pyproject.toml**

```ini
[pytest]
markers =
    vcr: record/replay HTTP via VCR
addopts = --record-mode=once
```

`--record-mode=once` 选项在第一次运行时记录 HTTP 交互，在后续运行中重放它们。

现在，只需用 `vcr` 标记装饰你的测试：

```python
@pytest.mark.vcr()
def test_agent_trajectory():
    # ...
```

第一次运行此测试时，你的智能体将进行真实网络调用，pytest 将在 `tests/cassettes` 目录中生成一个 cassette 文件 `test_agent_trajectory.yaml`。后续运行将使用该 cassette 来模拟真实网络调用，前提是智能体的请求与之前的运行相比没有变化。如果它们发生变化，测试将失败，你需要删除 cassette 并重新运行测试以记录新的交互。

当你修改提示词、添加新工具或更改预期轨迹时，保存的 cassettes 将过时，现有测试**将失败**。你应该删除相应的 cassette 文件并重新运行测试以记录新的交互。

---

*本文档由 LangChain 官方文档翻译而来*
