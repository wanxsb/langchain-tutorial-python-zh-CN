## 23. 多智能体模式：技能（Skills）

> 原文链接: https://docs.langchain.com/oss/python/langchain/multi-agent/skills

在 **Skills** 架构中，各种“专门能力”被打包为可调用的 **技能（skills）**，用来增强一个智能体的行为。技能本质上是“按需调用的、以提示词为主的特化能力”。

这个模式在概念上与 Jeremy Howard 提出的 **llms.txt** 十分类似：
- llms.txt 使用“工具调用”来渐进式暴露文档；
- Skills 模式则把同样的方法应用到“专门的 prompt 与领域知识”上，而不只限于文档页面。

---

## 关键特性（Key characteristics）

- **基于 prompt 的专门化**（Prompt-driven specialization）：
  - 技能主要由专门化的系统提示 / 上下文定义；
- **渐进式暴露（Progressive disclosure）**：
  - 技能会根据上下文或用户需求“按需出现”；
- **团队分工（Team distribution）**：
  - 不同团队可以独立开发和维护各自的技能；
- **轻量组合（Lightweight composition）**：
  - 技能比完整的子智能体更轻量，只是“给同一个智能体提供不同的专门化上下文”。

---

## 何时使用（When to use）

在以下场景适合使用 Skills 模式：
- 希望只有 **一个智能体**，但拥有许多可能的“专门化模式”；
- 不需要在不同技能之间强制执行严格的约束顺序；
- 不同团队需要独立开发各自的能力模块。

典型示例：
- **编程助手**：针对不同语言或任务的技能（如 `python_debugger`、`refactor_code`）；
- **知识库问答**：针对不同业务域的技能（如 `hr_policies`、`product_docs`）；
- **创意助手**：针对不同内容形式的技能（如 `blog_post_writer`、`social_copy`、`legal_review`）。

---

## 基本实现（Basic implementation）

最基础的 Skills 实现通常是一个“加载技能”的工具：

```python
from langchain.tools import tool
from langchain.agents import create_agent


@tool
def load_skill(skill_name: str) -> str:
    """加载一个专门化技能的提示词。

    Available skills:
    - write_sql: SQL query writing expert
    - review_legal_doc: Legal document reviewer

    Returns the skill's prompt and context.
    """
    # 从文件 / 数据库加载技能内容
    ...


agent = create_agent(
    model="gpt-4o",
    tools=[load_skill],
    system_prompt=(
        "You are a helpful assistant. "
        "You have access to two skills: "
        "write_sql and review_legal_doc. "
        "Use load_skill to access them."
    ),
)
```

更完整的实现可以参考官方教程：
- **Tutorial: Build a SQL assistant with on-demand skills**
  - 展示如何通过渐进式暴露（progressive disclosure）实现技能：
    - 智能体不是一开始就加载所有专门 prompt / schema；
    - 而是按需加载需要的技能。

---

## 扩展模式（Extending the pattern）

在自定义实现中，你可以在基础 Skills 模式上做进一步扩展：

### 1. 动态工具注册（Dynamic tool registration）

将“渐进式暴露”与 state 管理结合起来：
- 当加载某个技能时，**动态注册新工具**；
- 例如：加载 `database_admin` 技能时，同时：
  - 添加该技能的专门上下文（prompt / 文档）；
  - 注册一组数据库专用工具（如 backup、restore、migrate）。

这利用的是多智能体模式中常见的“工具 + 状态”机制：
- 工具更新 state；
- state 决定当前智能体具备哪些能力。

### 2. 分层技能（Hierarchical skills）

技能本身也可以定义“子技能”，形成树状结构：
- 例如：加载 `data_science` 技能后，使以下子技能可用：
  - `pandas_expert`
  - `visualization`
  - `statistical_analysis`
- 每个子技能都可以按需独立加载。

这种层级化方法的好处：
- 适合管理大型知识体系；
- 能将能力组织成逻辑分组；
- 按需发现并加载，从而实现更细粒度的渐进式上下文暴露。

---

*本文档由 LangChain 官方文档翻译而来*
