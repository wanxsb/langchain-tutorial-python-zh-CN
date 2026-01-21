# 7. Models（模型）

> 原文链接: https://docs.langchain.com/oss/python/langchain/models

LLM（大语言模型）是强大的 AI 工具，能够像人类一样理解和生成文本。它们功能多样，足以编写内容、翻译语言、总结和回答问题，而无需为每个任务进行专门训练。除了文本生成，许多模型还支持：
* **工具调用** - 调用外部工具（如数据库查询或 API 调用）并在响应中使用结果。
* **结构化输出** - 模型的响应被约束为遵循定义的格式。
* **多模态** - 处理和返回文本以外的数据，如图像、音频和视频。
* **推理** - 模型执行多步推理以得出结论。

模型是智能体的推理引擎。它们驱动智能体的决策过程，决定调用哪些工具、如何解释结果以及何时提供最终答案。您选择的模型的质量和能力直接影响智能体的基线可靠性和性能。不同的模型擅长不同的任务——有些更擅长遵循复杂指令，有些擅长结构化推理，有些支持更大的上下文窗口以处理更多信息。LangChain 的标准模型接口让您可以访问许多不同的提供商集成，这使得实验和切换模型以找到最适合您用例的模型变得容易。

有关特定提供商的集成信息和功能，请参阅提供商的聊天模型页面。

## 基本用法

模型可以通过两种方式使用：
1. **与智能体一起使用** - 在创建智能体时可以动态指定模型。
2. **独立使用** - 模型可以直接调用（在智能体循环之外），用于文本生成、分类或提取等任务，无需智能体框架。

相同的模型接口在这两种情况下都有效，这使您可以灵活地从简单开始，并根据需要扩展到更复杂的基于智能体的工作流。

### 初始化模型

在 LangChain 中使用独立模型的最简单方法是使用 `init_chat_model` 从您选择的聊天模型提供商初始化一个模型（以下示例）：

#### OpenAI

👉 阅读 [OpenAI 聊天模型集成文档](https://docs.langchain.com/oss/python/langchain/models)

```bash
pip install -U "langchain[openai]"
```

**使用 init_chat_model：**

```python
import os
from langchain.chat_models import init_chat_model

os.environ["OPENAI_API_KEY"] = "sk-..."

model = init_chat_model("gpt-4.1")
```

**使用模型类：**

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4.1")
```

#### Anthropic

👉 阅读 [Anthropic 聊天模型集成文档](https://docs.langchain.com/oss/python/langchain/models)

```bash
pip install -U "langchain[anthropic]"
```

**使用 init_chat_model：**

```python
import os
from langchain.chat_models import init_chat_model

os.environ["ANTHROPIC_API_KEY"] = "sk-..."

model = init_chat_model("claude-sonnet-4-5-20250929")
```

**使用模型类：**

```python
from langchain_anthropic import ChatAnthropic

model = ChatAnthropic(model="claude-sonnet-4-5-20250929")
```

#### Azure

👉 阅读 [Azure 聊天模型集成文档](https://docs.langchain.com/oss/python/langchain/models)

```bash
pip install -U "langchain[openai]"
```

**使用 init_chat_model：**

```python
import os
from langchain.chat_models import init_chat_model

os.environ["AZURE_OPENAI_API_KEY"] = "..."
os.environ["AZURE_OPENAI_ENDPOINT"] = "..."
os.environ["OPENAI_API_VERSION"] = "2025-03-01-preview"

model = init_chat_model(
    "azure_openai:gpt-4.1",
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
)
```

**使用模型类：**

```python
from langchain_openai import AzureChatOpenAI

model = AzureChatOpenAI(
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
    model="gpt-4.1",
)
```

#### Google Gemini

👉 阅读 [Google GenAI 聊天模型集成文档](https://docs.langchain.com/oss/python/langchain/models)

```bash
pip install -U "langchain[google-genai]"
```

**使用 init_chat_model：**

```python
import os
from langchain.chat_models import init_chat_model

os.environ["GOOGLE_API_KEY"] = "..."

model = init_chat_model("google_genai:gemini-2.5-flash-lite")
```

**使用模型类：**

```python
from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
```

#### AWS Bedrock

👉 阅读 [AWS Bedrock 聊天模型集成文档](https://docs.langchain.com/oss/python/langchain/models)

```bash
pip install -U "langchain[aws]"
```

**使用 init_chat_model：**

```python
from langchain.chat_models import init_chat_model

# 按照这里的步骤配置您的凭证：
# https://docs.aws.amazon.com/bedrock/latest/userguide/getting-started.html

model = init_chat_model(
    "anthropic.claude-3-5-sonnet-20240620-v1:0",
    model_provider="bedrock_converse",
)
```

**使用模型类：**

```python
from langchain_aws import ChatBedrock

model = ChatBedrock(
    model_id="anthropic.claude-3-5-sonnet-20240620-v1:0",
    model_provider="bedrock_converse",
)
```

#### HuggingFace

👉 阅读 [HuggingFace 聊天模型集成文档](https://docs.langchain.com/oss/python/langchain/models)

```bash
pip install -U "langchain[huggingface]"
```

**使用 init_chat_model：**

```python
import os
from langchain.chat_models import init_chat_model

os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_..."

model = init_chat_model(
    "microsoft/Phi-3-mini-4k-instruct",
    model_provider="huggingface",
    temperature=0.7,
    max_tokens=1024,
)
```

**使用模型类：**

```python
from langchain_huggingface import ChatHuggingFace

model = ChatHuggingFace(
    model_id="microsoft/Phi-3-mini-4k-instruct",
    temperature=0.7,
    max_tokens=1024,
)
```

**调用模型：**

```python
response = model.invoke("Why do parrots talk?")
```

有关更多详细信息，包括如何传递模型参数的信息，请参阅 `init_chat_model`。

### 支持的模型

LangChain 支持所有主要的模型提供商，包括 OpenAI、Anthropic、Google、Azure、AWS Bedrock 等。每个提供商都提供具有不同功能的各种模型。有关 LangChain 中支持的模型的完整列表，请参阅[集成页面](https://docs.langchain.com/oss/python/langchain/models)。

### 关键方法

**Invoke（调用）** - 模型接收消息作为输入，并在生成完整响应后输出消息。

**Stream（流式）** - 调用模型，但在生成时实时流式传输输出。

**Batch（批处理）** - 批量向模型发送多个请求以提高处理效率。

除了聊天模型，LangChain 还提供对其他相关技术的支持，如嵌入模型和向量存储。有关详细信息，请参阅[集成页面](https://docs.langchain.com/oss/python/langchain/models)。

## 参数

聊天模型接受可用于配置其行为的参数。支持的完整参数集因模型和提供商而异，但标准参数包括：

### model

**类型**: string  
**必需**: 是

您要使用的特定模型的名称或标识符。您也可以使用 ':' 格式在单个参数中指定模型及其提供商，例如 'openai:o1'。

### api_key

**类型**: string

与模型提供商进行身份验证所需的密钥。这通常在您注册访问模型时颁发。通常通过设置环境变量来访问。

### temperature

**类型**: number

控制模型输出的随机性。较高的数字使响应更具创造性；较低的数字使响应更具确定性。

### max_tokens

**类型**: number

限制响应中的总令牌数，有效控制输出的长度。

### timeout

**类型**: number

在取消请求之前等待模型响应的最长时间（以秒为单位）。

### max_retries

**类型**: number

如果请求由于网络错误或其他临时问题而失败，系统将尝试重新发送请求的最大次数。

## 调用

### Invoke（调用）

`invoke` 方法接受消息作为输入并返回完整的响应。这是最常用的方法：

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("gpt-4o-mini")

# 使用字符串（自动转换为 HumanMessage）
response = model.invoke("What is the capital of France?")
print(response.content)
# "The capital of France is Paris."

# 使用消息对象
from langchain_core.messages import HumanMessage, SystemMessage

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="What is 2+2?")
]
response = model.invoke(messages)
print(response.content)
# "2+2 equals 4."
```

### Stream（流式）

`stream` 方法允许您实时接收响应块，这对于长响应或需要显示进度的应用程序很有用：

```python
for chunk in model.stream("Tell me a story about a robot"):
    print(chunk.content, end="", flush=True)
```

### Batch（批处理）

`batch` 方法允许您同时处理多个请求，这对于提高吞吐量很有用：

```python
messages = [
    "What is the capital of France?",
    "What is the capital of Spain?",
    "What is the capital of Italy?",
]

responses = model.batch(messages)
for response in responses:
    print(response.content)
```

## 工具调用

许多现代 LLM 支持工具调用，允许模型请求执行外部函数。LangChain 通过 `bind_tools` 方法支持此功能：

```python
from langchain.tools import tool
from langchain.chat_models import init_chat_model

@tool
def get_weather(location: str) -> str:
    """获取指定位置的天气信息。"""
    return f"{location} 的天气：晴天，72°F"

model = init_chat_model("gpt-4o")
model_with_tools = model.bind_tools([get_weather])

response = model_with_tools.invoke("What's the weather in San Francisco?")
print(response.tool_calls)
# [{'name': 'get_weather', 'args': {'location': 'San Francisco'}, 'id': '...'}]
```

## 结构化输出

结构化输出允许您将模型的响应约束为遵循特定模式。LangChain 通过 `with_structured_output` 方法支持此功能：

```python
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

class WeatherInfo(BaseModel):
    """天气信息"""
    location: str = Field(description="城市名称")
    temperature: float = Field(description="温度（华氏度）")
    condition: str = Field(description="天气状况")

model = init_chat_model("gpt-4o")
structured_model = model.with_structured_output(WeatherInfo)

response = structured_model.invoke("What's the weather in San Francisco?")
print(response)
# WeatherInfo(location='San Francisco', temperature=72.0, condition='Sunny')
```

## 高级主题

### 模型配置文件

模型配置文件提供有关模型功能和能力的信息。您可以通过 `.profile` 属性访问这些信息：

```python
model = init_chat_model("gpt-4o")
print(model.profile)
# 显示模型支持的功能，如工具调用、结构化输出等
```

### 多模态

许多现代模型支持多模态输入，可以处理图像、音频和视频。LangChain 通过消息内容块支持此功能：

```python
from langchain_core.messages import HumanMessage
from langchain.chat_models import init_chat_model

model = init_chat_model("gpt-4o")

message = HumanMessage(
    content=[
        {"type": "text", "text": "这张图片中有什么？"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/image.jpg"}
        }
    ]
)

response = model.invoke(message)
```

### 推理

某些模型支持多步推理，允许模型在执行复杂任务时进行更深入的思考：

```python
model = init_chat_model("o1-preview")  # OpenAI 的推理模型

response = model.invoke("解决这个数学问题：如果一个圆的半径是 5，它的面积是多少？")
print(response.content)
```

### 本地模型

LangChain 支持运行本地模型，这对于隐私或成本考虑很有用：

```python
from langchain.chat_models import init_chat_model

# 使用本地模型（需要相应的本地模型服务器）
model = init_chat_model(
    "local:llama2",
    base_url="http://localhost:8000/v1"
)
```

### 提示缓存

某些提供商支持提示缓存，可以降低重复请求的延迟和成本：

```python
from langchain_core.messages import SystemMessage
from langchain.chat_models import init_chat_model

model = init_chat_model("claude-sonnet-4-5-20250929")

# 使用缓存控制的系统消息
system_message = SystemMessage(
    content="You are a helpful assistant.",
    additional_kwargs={"cache_control": {"type": "ephemeral"}}
)

response = model.invoke([
    system_message,
    {"role": "user", "content": "Hello!"}
])
```

### 服务器端工具使用

某些提供商支持服务器端工具执行，允许模型在服务器端直接调用工具：

```python
# 这取决于提供商的具体实现
# 某些模型可能支持服务器端工具执行
```

### 速率限制

您可以通过配置参数控制请求速率：

```python
model = init_chat_model(
    "gpt-4o",
    max_retries=3,
    timeout=30
)
```

### 基础 URL 或代理

对于本地部署或需要通过代理访问的模型，您可以指定基础 URL：

```python
model = init_chat_model(
    "gpt-4o",
    base_url="https://api.openai.com/v1",  # 或您的代理 URL
)
```

### 对数概率

某些模型支持返回对数概率，这对于分析模型的不确定性很有用：

```python
model = init_chat_model("gpt-4o", logprobs=True)

response = model.invoke("Why do parrots talk?")
print(response.response_metadata["logprobs"])
```

### 令牌使用

许多模型提供商会返回令牌使用信息作为调用响应的一部分。当可用时，此信息将包含在相应模型生成的 `AIMessage` 对象上。有关更多详细信息，请参阅[消息指南](https://docs.langchain.com/oss/python/langchain/models)。

某些提供商 API，特别是 OpenAI 和 Azure OpenAI 聊天完成，要求用户选择在流式上下文中接收令牌使用数据。有关详细信息，请参阅集成指南的流式使用元数据部分。

您可以使用回调或上下文管理器跟踪应用程序中跨模型的聚合令牌计数，如下所示：

**回调处理器：**

```python
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import UsageMetadataCallbackHandler

model_1 = init_chat_model(model="gpt-4o-mini")
model_2 = init_chat_model(model="claude-haiku-4-5-20251001")

callback = UsageMetadataCallbackHandler()
result_1 = model_1.invoke("Hello", config={"callbacks": [callback]})
result_2 = model_2.invoke("Hello", config={"callbacks": [callback]})
print(callback.usage_metadata)
```

**上下文管理器：**

```python
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import get_usage_metadata_callback

model_1 = init_chat_model(model="gpt-4o-mini")
model_2 = init_chat_model(model="claude-haiku-4-5-20251001")

with get_usage_metadata_callback() as cb:
    model_1.invoke("Hello")
    model_2.invoke("Hello")
    print(cb.usage_metadata)
```

### 调用配置

调用模型时，您可以使用 `RunnableConfig` 字典通过 `config` 参数传递其他配置。这提供了对执行行为、回调和元数据跟踪的运行时控制。常见的配置选项包括：

**使用配置调用：**

```python
response = model.invoke(
    "Tell me a joke",
    config={
        "run_name": "joke_generation",      # 此运行的自定义名称
        "tags": ["humor", "demo"],          # 用于分类的标签
        "metadata": {"user_id": "123"},     # 自定义元数据
        "callbacks": [my_callback_handler], # 回调处理器
    }
)
```

这些配置值在以下情况下特别有用：
* 使用 LangSmith 跟踪进行调试
* 实现自定义日志记录或监控
* 在生产中控制资源使用
* 跨复杂管道跟踪调用

**关键配置属性：**

- **run_name** (string) - 在日志和跟踪中标识此特定调用。不被子调用继承。
- **tags** (string[]) - 由所有子调用继承的标签，用于在调试工具中进行过滤和组织。
- **metadata** (object) - 用于跟踪其他上下文的自定义键值对，由所有子调用继承。
- **max_concurrency** (number) - 在使用 `batch()` 或 `batch_as_completed()` 时控制最大并行调用数。
- **callbacks** (array) - 用于在执行期间监控和响应事件的处理器。
- **recursion_limit** (number) - 链的最大递归深度，以防止复杂管道中的无限循环。

有关所有支持的属性，请参阅完整的 `RunnableConfig` 参考。

### 可配置模型

您还可以通过指定 `configurable_fields` 创建运行时可配置的模型。如果您不指定模型值，则默认情况下 `'model'` 和 `'model_provider'` 将是可配置的。

```python
from langchain.chat_models import init_chat_model

configurable_model = init_chat_model(temperature=0)

configurable_model.invoke(
    "what's your name",
    config={"configurable": {"model": "gpt-5-nano"}},  # 使用 GPT-5-Nano 运行
)
configurable_model.invoke(
    "what's your name",
    config={"configurable": {"model": "claude-sonnet-4-5-20250929"}},  # 使用 Claude 运行
)
```

**具有默认值的可配置模型：**

我们可以创建一个具有默认模型值的可配置模型，指定哪些参数是可配置的，并为可配置参数添加前缀：

```python
first_model = init_chat_model(
    model="gpt-4.1-mini",
    temperature=0,
    configurable_fields=("model", "model_provider", "temperature", "max_tokens"),
    config_prefix="first",  # 当您有一个包含多个模型的链时很有用
)

first_model.invoke("what's your name")
```

```python
first_model.invoke(
    "what's your name",
    config={
        "configurable": {
            "first_model": "claude-sonnet-4-5-20250929",
            "first_temperature": 0.5,
            "first_max_tokens": 100,
        }
    },
)
```

有关 `configurable_fields` 和 `config_prefix` 的更多详细信息，请参阅 `init_chat_model` 参考。

**声明式使用可配置模型：**

我们可以在可配置模型上调用声明式操作，如 `bind_tools`、`with_structured_output`、`with_configurable` 等，并以与常规实例化的聊天模型对象相同的方式链接可配置模型：

```python
from pydantic import BaseModel, Field

class GetWeather(BaseModel):
    """获取指定位置的当前天气"""
    location: str = Field(..., description="城市和州，例如 San Francisco, CA")

class GetPopulation(BaseModel):
    """获取指定位置的当前人口"""
    location: str = Field(..., description="城市和州，例如 San Francisco, CA")

model = init_chat_model(temperature=0)
model_with_tools = model.bind_tools([GetWeather, GetPopulation])

model_with_tools.invoke(
    "what's bigger in 2024 LA or NYC", 
    config={"configurable": {"model": "gpt-4.1-mini"}}
).tool_calls
```

---

*本文档由 LangChain 官方文档翻译而来*
