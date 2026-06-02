# LangChain 源码阅读笔记

> 本文档由 Cline 在与用户进行源码阅读探讨时自动维护，记录 LangChain 的架构、核心逻辑和设计决策。

---

## 代码库整体架构

### Monorepo 顶层结构

LangChain 是一个 **Python monorepo**，使用 `uv` 管理多包依赖。核心目录 `libs/` 下包含多个**独立版本化**的子包：

```
langchain/
├── libs/
│   ├── core/              # langchain-core: 基础抽象层（协议、接口、原语）
│   ├── langchain/         # langchain-classic: 旧版/遗留代码
│   ├── langchain_v1/      # 当前活跃的 langchain 包（最新主力）
│   ├── partners/          # 第三方集成（15+ 个独立包）
│   ├── text-splitters/    # 文档切分工具
│   ├── standard-tests/    # 跨集成共享的标准化测试套件
│   └── model-profiles/    # 模型配置数据
└── .github/               # CI/CD 流水线和模板
```

### 分层架构（三层设计）

```
┌──────────────────────────────────────────────────┐
│              集成层 (partners/)                     │
│  OpenAI | Anthropic | Ollama | Groq | Mistral ... │
│  具体的第三方服务适配器                               │
└──────────────────────────────────────────────────┘
                        ↓ 依赖
┌──────────────────────────────────────────────────┐
│            实现层 (langchain_v1/)                   │
│  create_agent() | 中间件系统 | ToolNode           │
│  面向用户的高层 API                                  │
└──────────────────────────────────────────────────┘
                        ↓ 依赖
┌──────────────────────────────────────────────────┐
│               核心层 (core/)                        │
│  Runnable | BaseChatModel | BaseTool | Messages   │
│  Prompts | VectorStores | Callbacks | Tracers     │
│  无第三方依赖的纯抽象                                 │
└──────────────────────────────────────────────────┘
```

### 关键设计原则

1. **核心层零第三方集成依赖**：`langchain-core` 仅依赖 `pydantic`、`PyYAML`、`tenacity`、`langsmith` 等基础库，不引入任何 LLM 提供商的 SDK
2. **Runnable 协议**：所有组件都实现 `Runnable` 接口，支持 `invoke`/`ainvoke`/`stream`/`batch` 四种统一调用方式
3. **Pydantic 驱动**：几乎所有数据模型基于 Pydantic v2，支持序列化/反序列化
4. **包名规范**：partner 包遵循 `langchain-{provider}` 命名

---

## langchain-core（核心抽象层）

> 路径：`libs/core/langchain_core/`  
> PyPI 包名：`langchain-core`（v1.4.0）

### 模块地图

| 模块 | 路径 | 职责 |
|------|------|------|
| **Runnables** | `runnables/` | LCEL（LangChain Expression Language）的实现，核心中的核心 |
| **Language Models** | `language_models/` | LLM/ChatModel 基类、模型 Profile、流式支持 |
| **Messages** | `messages/` | 消息类型系统（Human/AI/System/Tool）+ 多厂商 block 翻译器 |
| **Tools** | `tools/` | Tool 基类、StructuredTool、tool 装饰器 |
| **Prompts** | `prompts/` | PromptTemplate、ChatPromptTemplate、FewShot |
| **VectorStores** | `vectorstores/` | 向量存储基类、内存实现 |
| **Documents** | `documents/` | Document 数据模型、压缩器 |
| **Embeddings** | `embeddings/` | Embeddings 基类、Fake Embeddings |
| **Output Parsers** | `output_parsers/` | JSON/Pydantic/XML/String/List 解析器 |
| **Callbacks** | `callbacks/` | 回调管理器（同步/异步） |
| **Tracers** | `tracers/` | 追踪系统（LangSmith 集成、事件流、日志流） |
| **Indexing** | `indexing/` | 文档索引 API、记录管理器 |
| **Load** | `load/` | 序列化/反序列化框架 |
| **Security** | `_security/` | SSRF 防护、安全策略 |

### Runnable 家族（LCEL 核心）

`Runnable` 是 LangChain 最重要的抽象。所有组件都是 `Runnable`，支持 `|` 管道运算符组合：

```
Runnable
├── RunnableSerializable          # 支持序列化
├── RunnableSequence              # 顺序链（通过 | 创建）
├── RunnableParallel/RunnableMap  # 并行执行
├── RunnableLambda/Generator      # 函数式包装
├── RunnablePassthrough/Assign/Pick  # 数据流转/赋值
├── RunnableBranch                # 条件分支
├── RunnableWithFallbacks         # 降级回退
├── RunnableWithMessageHistory    # 消息历史注入
└── RunnableConfig                # 配置对象
```

**核心执行方法**：`invoke()` / `ainvoke()` / `stream()` / `batch()`

### 消息类型层次

均继承 `BaseMessage`：`HumanMessage` / `AIMessage` / `SystemMessage` / `ToolMessage` / `ChatMessage`

`block_translators/` 子模块负责 OpenAI、Anthropic、Google、Bedrock 等厂商的内容块格式互转。

### BaseChatModel

位于 `libs/core/langchain_core/language_models/chat_models.py`：
- 继承链：`BaseLanguageModel` → `RunnableSerializable`
- 必须实现的抽象方法：`_generate()` / `_agenerate()` / `_stream()` / `_astream()`
- 内置支持：缓存、回调、token 计数、重试、rate limiting
- 通过 `ModelProfile` 描述模型能力（tool calling/vision/json_mode 等）


---

## langchain_v1（当前主力实现层）

> 路径：`libs/langchain_v1/langchain/`  
> PyPI 包名：`langchain`（v1.3.2）  
> 依赖：`langchain-core>=1.4.0,<2.0.0` + `langgraph>=1.2.3,<1.3.0`

### 包结构

```
langchain/
├── agents/           # Agent 系统（核心卖点）
│   ├── factory.py    # create_agent() 工厂函数
│   ├── structured_output.py
│   └── middleware/   # 15 个内置中间件
├── chat_models/      # Chat Model 基类/适配
├── embeddings/       # Embeddings 基类/适配
├── tools/            # ToolNode（用于 LangGraph）
├── messages/         # 消息相关
└── rate_limiters/    # 速率限制器
```

### Agent 中间件系统（核心创新）

通过 `create_agent(model, tools, middleware=[...])` 一键创建 Agent。

中间件通过 hook 系统注入到 Agent 执行流程：

| Hook | 触发时机 |
|------|----------|
| `before_agent` | Agent 启动前 |
| `before_model` | 每次模型调用前 |
| `after_model` | 每次模型调用后 |
| `after_agent` | Agent 结束后 |
| `wrap_tool_call` | 包装工具调用 |

内置中间件一览：

| 中间件 | 功能 |
|--------|------|
| `SummarizationMiddleware` | 对话过长时自动摘要 |
| `ContextEditingMiddleware` | 上下文编辑/清空 |
| `ToolRetryMiddleware` | 工具调用失败重试 |
| `ModelRetryMiddleware` | 模型调用失败重试 |
| `ModelFallbackMiddleware` | 模型降级回退 |
| `ModelCallLimitMiddleware` | 限制模型调用次数 |
| `ToolCallLimitMiddleware` | 限制工具调用次数 |
| `HumanInTheLoopMiddleware` | 人工审批 |
| `PIIScrubbingMiddleware` | PII 脱敏 |
| `FileSearchMiddleware` | 文件系统搜索 |
| `TodoListMiddleware` | 任务清单追踪 |
| `ToolSelectionMiddleware` | 工具选择优化 |
| `ShellToolMiddleware` | Shell 安全审查 |
| `ToolEmulatorMiddleware` | 工具模拟 |

### Agent 状态机

Agent 底层是一个 LangGraph 状态图。核心状态 `AgentState`：包含 `messages`（对话历史）和路由（"model" ↔ "tools" → "end"）。中间件通过拦截和修改 `AgentState` 来实现各种交叉关注点。


---

## langchain-classic（遗留代码）

> 路径：`libs/langchain/langchain_classic/`  
> 状态：**仅维护，不再添加新功能**

旧版 LangChain，包含大量集成代码（文档加载器 100+、向量存储 50+、LLM 适配器 50+、工具 80+ 等）。内容逐步迁移到独立 partner 包中。

---

## partners/（第三方集成层）

> 路径：`libs/partners/`

本仓库内 17 个 partner 包：

| Partner | 类型 |
|---------|------|
| OpenAI / Anthropic / Ollama / Groq / MistralAI / DeepSeek / Fireworks / Perplexity / xAI / OpenRouter / HuggingFace | 模型提供商 |
| Chroma / Qdrant | 向量数据库 |
| Nomic | 嵌入模型 |
| Exa | 搜索 API |

另有 `langchain-google`、`langchain-aws` 等在独立仓库维护。

---

## 核心概念速查

| 概念 | 说明 | 所在 |
|------|------|------|
| **Runnable** | 可执行单元的统一协议（invoke/stream/batch） | core |
| **LCEL** | LangChain Expression Language，`|` 管道运算符 | core |
| **BaseChatModel** | 聊天模型抽象基类 | core |
| **BaseTool** | 工具抽象基类 | core |
| **create_agent** | Agent 创建工厂函数 | langchain_v1 |
| **Middleware** | Agent 中间件，AOP 风格拦截 | langchain_v1 |
| **AgentState** | Agent 状态（消息 + 路由） | langchain_v1 |
| **ToolNode** | LangGraph 工具执行节点 | langchain_v1 |
| **ModelProfile** | 模型能力描述 | core |
| **BaseMessage** | 所有消息类型的基类 | core |
| **VectorStore** | 向量存储抽象 | core |
| **PromptTemplate** | 提示模板 | core |

---

## 架构亮点深度分析

表面上看模块不多，但 LangChain 有几个**非直觉**的精妙设计。

### 亮点 1：LCEL — 类型安全的管道组合

`Runnable[Input, Output]` 是带泛型参数的。`__or__` 运算符的定义是：

```python
# libs/core/langchain_core/runnables/base.py:619
def __or__(
    self,
    other: Runnable[Any, Other],
) -> RunnableSerializable[Input, Other]:
```

这意味着 `Runnable[A, B] | Runnable[B, C]` → `Runnable[A, C]`。**类型流过了管道**。Python 的类型检查器（mypy/pyright）可以在编译时验证链条的类型正确性。这不是简单的字符串拼接链——每个环节的输入输出类型都有编译期保障。

同时，`other` 的类型签名非常灵活，可以是 `Runnable`、`Callable`、甚至 `dict`（此时自动转为 `RunnableMap`）。`pick()` 和 `assign()` 方法则提供了对管道中 dict 数据的流式操作能力。

### 亮点 2：统一调用协议 — 不只是 4 个方法

所有 `Runnable` 暴露同一组方法：
```
invoke / ainvoke    → 单次调用（同步/异步）
batch / abatch      → 批量并行调用
stream / astream    → 流式输出（SSE 风格）
astream_events      → 结构化事件流（v2 实现，精确到每个子步骤）
astream_log         → 带日志的流式输出
```

关键不是一个接口有 4 个方法，而是**切换调用方式不需要修改链条的构建逻辑**。同一个 `chain = prompt | model | parser` 可以：
- `chain.invoke(x)` → 一次性拿到结果
- `chain.stream(x)` → 流式 token
- `chain.batch([x1, x2, x3])` → 自动并发

### 亮点 3：Agent 中间件 — AOP 风格的 Agent 编程

这是 v1 最被低估的创新。在 `libs/langchain_v1/langchain/agents/factory.py` 中，`create_agent` 本质上构建的是一个 LangGraph 状态图。中间件系统通过洋葱模型（inner-first）组合多个 hook：

```
before_agent → [before_model → model → after_model ↔ tools] → after_agent
                    ↑________ 中间件可拦截每一层 _________↑
```

一个中间件可以：
- **修改** `ModelRequest`（注入/删除消息、切换模型）
- **拦截** `ModelResponse`（解析结构化输出、翻译 tool call 格式）
- **跳转** 到任意节点（`JumpTo = "model" | "tools" | "end"`）
- **注入** `Command` 到 agent 执行流

与 LangChain Classic 的 Agent 不同，中间件是**可组合的**。`[ModelRetry, ToolRetry, Summarization]` 三个中间件组合在一起，不需要修改任何 agent 代码，也不需要它们知道彼此的存在。

### 亮点 4：运行时可配置的字段系统

`configurable_fields()` 允许在**运行时**通过 `RunnableConfig` 动态注入参数，**不改变链条结构**：

```python
# 构建时固定链条
chain = prompt | model | parser

# 运行时动态切换 model、temperature 等
chain.invoke(x, config={"configurable": {"model": "gpt-4o", "temperature": 0}})
```

这在 LangGraph 的多轮 agent 中至关重要——同一个 `config` 对象贯穿整个会话，checkpointer 也通过 config 挂载。

### 亮点 5：结构化事件流 v2

`astream_events` v2（`libs/core/langchain_core/tracers/event_stream.py`）不只是简单的 token 流。它产生**类型标记的**结构化事件：

- `on_chat_model_start` / `on_chat_model_stream` / `on_chat_model_end`
- `on_tool_start` / `on_tool_end`
- `on_retriever_start` / `on_retriever_end`
- 自定义事件

这使得 UI 层可以精确知道"当前正在调用哪个工具""模型正在生成第几个 token"，而不是从原始 token 流中猜测。

### 亮点 6：多厂商内容块翻译器

`libs/core/langchain_core/messages/block_translators/` 包含 OpenAI、Anthropic、Google (GenAI/VertexAI)、Bedrock、Groq 的专用翻译器。不同厂商对 image block、tool call block 的内部表示完全异构，但这些差异被封装在翻译器中，上层代码完全无感。

### 亮点 7：延迟导入机制

每个 `__init__.py` 使用 `_dynamic_imports` + `__getattr__` 实现按需加载：

```python
# libs/core/langchain_core/runnables/__init__.py
def __getattr__(attr_name: str) -> object:
    module_name = _dynamic_imports.get(attr_name)
    result = import_attr(attr_name, module_name, __spec__.parent)
    globals()[attr_name] = result
    return result
```

这意味着 `from langchain_core.runnables import Runnable` 不会加载整个 runnables 模块树，只在首次访问时触发导入。

---

## Runnable 接口深度剖析

> 源码位置：`libs/core/langchain_core/runnables/base.py`  
> 关键类：`Runnable[Input, Output]`（line 125）、`RunnableSequence`（line ~2980）、`RunnableParallel`（line ~3743）

### 1. 类型系统：泛型参数 `Input` 和 `Output`

```python
class Runnable(ABC, Generic[Input, Output]):
```

`Runnable` 是 Python 的 `Generic`，携带两个类型参数：
- `Input` — 输入类型
- `Output` — 输出类型

这两个类型可以通过 `InputType` / `OutputType` property 在**运行时**反射获取。反射逻辑（line 300-364）遍历 MRO 和 `__orig_bases__`，自动从 Pydantic 泛型元数据或 `GenericAlias` 提取类型参数。这意味着：

```python
class MyRunnable(Runnable[str, int]):
    ...

r = MyRunnable()
r.InputType   # → <class 'str'>
r.OutputType  # → <class 'int'>
```

### 2. 统一调用协议（"Public API" 区，line 820+）

| 方法 | 签名 | 默认实现 |
|------|------|---------|
| `invoke(input, config)` | 抽象方法，**必须**子类覆写 | — |
| `ainvoke(input, config)` | 异步版，默认用 `run_in_executor` 包同步 `invoke` | 线程池桥接 |
| `batch(inputs, config)` | 默认并行调 `invoke`（`ThreadPoolExecutor`） | 自动并发 |
| `abatch(inputs, config)` | 默认并行调 `ainvoke`（`asyncio.gather`） | 自动并发 |
| `batch_as_completed(inputs)` | 按完成顺序 yield `(index, output)` | `FIRST_COMPLETED` |
| `stream(input, config)` | 默认 yield `invoke()` 的单个结果 | 需覆写才有意义 |
| `astream(input, config)` | 异步流式 | 需覆写才有意义 |
| `astream_events(input, config)` | **结构化事件流 v2**，v1 已弃用 | 产生 `StreamEvent` |
| `astream_log(input, config)` | 带日志的流式 | **已弃用**，用 `astream` 替代 |

**关键洞察**：只有 `invoke` 是 `@abstractmethod`。其他所有方法都有默认实现，通过 `invoke` 来桥接。这意味着**实现一个新的 Runnable 只需覆写 `invoke` 一个方法**，async/stream/batch 全部自动获得。

### 3. 组合原语

#### 3.1 `__or__` — 管道运算符（line 619）

```python
def __or__(self, other: Runnable[Any, Other]) -> RunnableSerializable[Input, Other]:
    return RunnableSequence(self, coerce_to_runnable(other))
```

`other` 的类型签名极其灵活（5 种联合类型），`coerce_to_runnable` 会自动将普通 callable 或 dict 包装为 Runnable：

- `Runnable` → 直接使用
- `Callable` → 包装为 `RunnableLambda`
- `dict` → 包装为 `RunnableParallel`

同时定义了 `__ror__`（line 640），所以 `dict | runnable` 也合法。

#### 3.2 `RunnableSequence` 的扁平化优化（line 3089-3120）

```python
def __init__(self, *steps):
    for step in steps:
        if isinstance(step, RunnableSequence):
            steps_flat.extend(step.steps)  # 扁平化，避免嵌套
        else:
            steps_flat.append(coerce_to_runnable(step))
```

当你写 `a | b | c | d` 时，内部不会被嵌套成 `(a|b)|(c|d)`，而是扁平化为 `[a, b, c, d]`。`RunnableSequence.__or__`（line 3254）进一步优化：两个 sequence 拼接时直接合并 steps 列表。

#### 3.3 `RunnableParallel` — 并行执行（line 3743）

```python
sequence = runnable_1 | {
    "mul_two": runnable_2,
    "mul_three": runnable_3,
}
```

dict 字面量在 `|` 管道中被 `coerce_to_runnable` 转为 `RunnableParallel`。每个子 Runnable 接收**相同的输入**，但独立并发执行，结果合并为一个 dict。

### 4. 流式执行的实现细节

`RunnableSequence` 的流式执行使用**流水线模型**（line 3643-3689）：

```python
def _transform(self, inputs: Iterator[Input], ...) -> Iterator[Output]:
    final_pipeline = cast("Iterator[Output]", inputs)
    for idx, step in enumerate(self.steps):
        final_pipeline = step.transform(final_pipeline, config)
    yield from final_pipeline
```

重要行为：如果序列中某个 step 不支持 `transform`（如 `RunnableLambda` 默认不支持），它会在内存中**缓冲完所有输入**后才开始输出。所以**流式中断的位置取决于不支持 transform 的第一个 step**。

`stream()` 方法（line 3706）本质上就是：`yield from self.transform(iter([input]), ...)`。

### 5. `batch` 的智能并行（line 3385-3450）

`RunnableSequence.batch` 的默认实现不是简单的 "每步并行调 invoke"，而是**逐步骤、按剩余有效输入**批量调用。如果某个输入在中间步骤失败且 `return_exceptions=True`，后续步骤的 batch 会跳过它，只对存活输入继续。

### 6. 横切关注点方法（"Standard Methods"，line 1900+）

所有 Runnable 都继承以下修饰方法，且它们返回新的 Runnable（装饰器模式，不修改原对象）：

| 方法 | 作用 |
|------|------|
| `.with_retry(stop_after_attempt=3)` | 失败自动重试，支持指数退避 + jitter |
| `.with_fallbacks([fallback1, fallback2])` | 失败时依次尝试降级方案 |
| `.with_listeners(on_start=..., on_end=...)` | 生命周期回调（通过 Tracer 实现） |
| `.with_types(input_type=..., output_type=...)` | 手动指定类型参数 |
| `.configurable_fields(**kwargs)` | 标记某些字段可在运行时通过 config 配置 |
| `.configurable_alternatives(...)` | 标记可切换的替代实现 |
| `.bind(**kwargs)` | 绑定额外参数（类似 `functools.partial`） |
| `.map()` | 返回 `RunnableEach`，对列表每个元素调用 |
| `.pick(keys)` | 从输出 dict 中挑选指定 key |
| `.assign(**kwargs)` | 向输出 dict 追加新字段 |

### 7. `RunnableConfig` — 贯穿全链的上下文（`runnables/config.py`）

```python
class RunnableConfig(TypedDict, total=False):
    tags: list[str]               # 用于追踪过滤
    metadata: dict[str, Any]      # 上下文元数据
    callbacks: Callbacks          # 回调处理器
    run_name: str                 # 当前运行的名称
    max_concurrency: int          # 并行度控制
    recursion_limit: int          # 递归深度限制
    configurable: dict[str, Any]  # 运行时可配置字段的值
    run_id: UUID                  # 运行 ID
```

`config` 对象贯穿整个调用链，从顶层 `invoke` 一直传递到最深层。**这个设计是 LangChain 可观测性的基础**——所有追踪、回调、运行时配置切换都依赖 config 的传递。

### 设计要点总结

1. **最小实现成本**：只需覆写 `invoke`，其他方法自动桥接
2. **组合优于继承**：`|` 管道 + `dict` 并行 + `.with_*` 修饰器 = 声明式构建
3. **类型流经管道**：`Runnable[A,B] | Runnable[B,C]` → `Runnable[A,C]`
4. **扁平化优化**：嵌套 `Sequence` 自动摊平为线性数组
5. **config 上下文传递**：所有调用都携带 `RunnableConfig`，支持追踪、回调、动态配置
---

## 精读：三份核心文件

### 文件一：`config.py` — 配置系统的"血液"

> 路径：`libs/core/langchain_core/runnables/config.py`（673 行）

#### 1. `RunnableConfig` — 配置的形态（line 49-120）

`RunnableConfig` 是一个 `TypedDict(total=False)`（所有字段可选），有 8 个标准字段。设计精妙之处：**它同时作为 dict，可以在标准字段之外存储任意 key**。`ensure_config` 会把非标准 key 自动归入 `configurable` 字段。

#### 2. `var_child_runnable_config` — 隐式配置传递（line 166）

```python
var_child_runnable_config: ContextVar[RunnableConfig | None] = ContextVar(
    "child_runnable_config", default=None
)
```

这是 config 跨调用栈**自动传递**的核心。使用 Python 的 `ContextVar`（支持 async），父调用设置后所有子调用自动继承，无需显式传参。

#### 3. `ensure_config` — 配置标准化（line 247-300）

**最重要的函数之一**。每次 `invoke` 入口都调用：

1. 创建默认 config（tags=[], metadata={}, callbacks=None, recursion_limit=25, configurable={}）
2. 从 `var_child_runnable_config` 继承父 config（**COPIABLE_KEYS** deep copy，避免引用共享）
3. 显式传入的 `config` 覆盖
4. 非标准 key 归入 `configurable`
5. `model` 和 `checkpoint_ns` 自动复制到 `metadata`（给 LangSmith 追踪用）

#### 4. `merge_configs` — 配置合并（line 391-454）

每字段独立合并，不同字段有不同语义：

| 字段 | 合并策略 |
|------|---------|
| `tags` | 取并集 + 排序 |
| `metadata` | 字典浅合并 |
| `configurable` | 字典浅合并 |
| `callbacks` | 6 种情况：None/list/Manager 两两组合 |
| `recursion_limit` | 非默认值才覆盖 |
| 其他 | 后覆盖前 |

#### 5. `set_config_context` — 上下文管理器（line 216-244）

使用 `contextvars.copy_context()` 创建隔离上下文，设置 `var_child_runnable_config` 和 LangSmith tracing context。退出时恢复。**保证嵌套调用中 config 隔离**。

#### 6. `ContextThreadPoolExecutor` — context-aware 线程池（line 567-616）

标准 `ThreadPoolExecutor` 不传递 `ContextVar`。这个子类用 `copy_context().run()` 把上下文复制到工作线程，**使 batch 中每个子任务都能获取父 config**。`map()` 方法还针对批量做了优化：预先创建所有 context 副本而非每次调用时复制。

#### 7. `run_in_executor` — 同步桥接到异步（line 638-672）

默认 `ainvoke` 就是把同步 `invoke` 丢到线程池执行。还处理了一个 tricky 问题：`StopIteration` 不能设置到 `asyncio.Future`（否则 future 永久 pending），捕获后转为 `RuntimeError`。

---

### 文件二：`configurable.py` — 运行时动态配置

> 路径：`libs/core/langchain_core/runnables/configurable.py`（629 行）

#### 核心设计：`DynamicRunnable` — 模板方法模式（line 49）

```python
class DynamicRunnable(RunnableSerializable[Input, Output]):
    default: RunnableSerializable[Input, Output]
```

所有 `invoke`/`stream`/`batch` 方法遵循同一模式：
```python
def invoke(self, input, config=None, **kwargs):
    runnable, config = self.prepare(config)  # 子类决定用哪个实现
    return runnable.invoke(input, config, **kwargs)
```

`prepare()`（line 120-134）递归穿透多层 `DynamicRunnable`，直到拿到 **非动态的 concrete Runnable**。

#### 子类一：`RunnableConfigurableFields` — 动态修改属性（line 318-459）

```python
model = ChatOpenAI(temperature=0).configurable_fields(
    temperature=ConfigurableField(id="temperature")
)
chain.invoke(x, config={"configurable": {"temperature": 0.9}})
```

`_prepare` 核心：从 `config.configurable` 提取匹配字段，**重新实例化**底层对象（`self.default.__class__(**{**init_params, **overrides})`）。没有覆盖值时直接返回 `self.default` 避免不必要的实例化。支持三种字段：`ConfigurableField`（单值）、`ConfigurableFieldSingleOption`（单选）、`ConfigurableFieldMultiOption`（多选）。

#### 子类二：`RunnableConfigurableAlternatives` — 动态切换实现（line 475+）

```python
prompt = PromptTemplate.from_template("joke").configurable_alternatives(
    ConfigurableField(id="prompt"), default_key="joke",
    poem=PromptTemplate.from_template("poem"),
)
```

`prefix_keys=True` 时给 config key 加命名空间前缀（如 `model==gpt3/temperature`）。`config_specs` 用 `StrEnum` 动态生成 schema 枚举。

#### 隐藏的 `__getattr__` 代理（line 279-315）

`DynamicRunnable` 覆写了 `__getattr__`，把属性访问代理到 `self.default`。还能识别参数中的 `configurable` dict 并先 `prepare` 再调用。**这使 `runnable.bind_tools(...)` 等链式调用也能正确处理动态配置**。

---

### 文件三：`base.py` — Runnable 的完整实现

> 路径：`libs/core/langchain_core/runnables/base.py`（234KB，~7000 行）

#### 结构导航（按关键行号）

| 行号 | 内容 |
|------|------|
| L125-300 | `Runnable` 抽象基类：类型反射、`get_name`、schema related |
| L301-490 | `input_schema`/`output_schema`：自动生成 Pydantic model |
| L490-618 | `get_graph`、`get_prompts` |
| L619-708 | **`__or__`/`__ror__`/`pipe`**：管道组合入口 |
| L710-818 | `pick`/`assign`：dict 数据操作 |
| L820-870 | **`invoke`（抽象方法）/`ainvoke`** |
| L868-1050 | **`batch`/`abatch`/`batch_as_completed`**：批量并行 |
| L1050-1270 | `stream`/`astream`/`astream_log`：流式 |
| L1270-1950 | `astream_events`：结构化事件流 |
| L2038-2125 | **`with_retry`/`map`** |
| L2125-2201 | **`with_fallbacks`** |
| L2792-2980 | **`configurable_fields`/`configurable_alternatives`** |
| L2980-3741 | **`RunnableSequence`**：invoke/stream/batch/_transform |
| L3743-4824 | **`RunnableParallel`**：并行执行 |
| L4824-5400 | **`RunnableLambda`**：函数→Runnable |
| L5400-5800 | **`RunnableGenerator`**：生成器→Runnable |
| L6400-6700 | **`RunnableBinding`**：参数绑定 |

#### 关键发现

**1. 只有一个抽象方法**：整个 `Runnable` 中只有 `invoke` 是 `@abstractmethod`。实现新 Runnable 成本极低。

**2. `RunnableSequence.invoke`（line 3309-3342）的核心模式**：
```python
run_manager = callback_manager.on_chain_start(...)
for i, step in enumerate(self.steps):
    config = patch_config(config, callbacks=run_manager.get_child(f"seq:step:{i+1}"))
    with set_config_context(config) as context:
        input_ = context.run(step.invoke, input_, config, **kwargs)
run_manager.on_chain_end(input_)
```
每步都在子 callback manager 下运行，用 `set_config_context` 保证 ContextVar 传递。

**3. 流式是流水线模型**（line 3643-3664）：
```python
def _transform(self, inputs, run_manager, config, **kwargs):
    final_pipeline = cast("Iterator[Output]", inputs)
    for idx, step in enumerate(self.steps):
        final_pipeline = step.transform(final_pipeline, config)
---

## 专题：`|` 管道符号的完整实现链路

以 `prompt | model | parser` 为例，从左到右逐步执行。

### 第一步：`prompt | model`

Python 调用 `prompt.__or__(model)`。

`Runnable.__or__`（`base.py` L619）做了两件事：

```python
def __or__(self, other):
    return RunnableSequence(self, coerce_to_runnable(other))
```

`coerce_to_runnable`（L6489）负责把非 Runnable 的东西转为 Runnable：

```python
def coerce_to_runnable(thing):
    if isinstance(thing, Runnable):      return thing
    if is_async_generator(thing) or inspect.isgeneratorfunction(thing):
        return RunnableGenerator(thing)  # 生成器
    if callable(thing):                  return RunnableLambda(thing)
    if isinstance(thing, dict):          return RunnableParallel(thing)
    raise TypeError(...)
```

### 第二步：`RunnableSequence(...) | parser`

由于左边已经是 `RunnableSequence`，这里调用的是 `RunnableSequence` 覆写的 `__or__`：

```python
def __or__(self, other):
    if isinstance(other, RunnableSequence):
        return RunnableSequence(
            self.first, *self.middle, self.last,
            other.first, *other.middle, other.last,
        )
    return RunnableSequence(
        self.first, *self.middle, self.last,
        coerce_to_runnable(other),
    )
```

### 第三步：RunnableSequence 的扁平化魔法（L3089-3128）

```python
def __init__(self, *steps):
    steps_flat = []
    for step in steps:
        if isinstance(step, RunnableSequence):
            steps_flat.extend(step.steps)  # ← 关键！
        else:
            steps_flat.append(coerce_to_runnable(step))
    # first = steps_flat[0], middle = steps_flat[1:-1], last = steps_flat[-1]
    super().__init__(first=steps_flat[0], middle=list(steps_flat[1:-1]), last=steps_flat[-1])
```

流程追踪：
1. `RunnableSequence` 收到 args: `(prompt, model)` → 都不是 Sequence → `steps_flat = [prompt, model]`
2. `RunnableSequence` 收到 args: `(RunnableSequence(prompt, model), parser)`
3. 第一个 arg 是 Sequence → `steps_flat.extend([prompt, model])` → 然后 append parser → `[prompt, model, parser]`

最终结构：**`first=prompt, middle=[model], last=parser`**，完全扁平，没有嵌套。

### 第四步：`chain.invoke(x)` 执行

```python
def invoke(self, input, config=None, **kwargs):
    run_manager = callback_manager.on_chain_start(...)
    for i, step in enumerate(self.steps):  # [prompt, model, parser]
        config = patch_config(config,
            callbacks=run_manager.get_child(f"seq:step:{i+1}"))
        with set_config_context(config) as context:
            input_ = context.run(step.invoke, input_, config, **kwargs)
    run_manager.on_chain_end(input_)
    return input_
```

每步在子 callback manager 下运行，config 通过 ContextVar 自动传递。

### 完整流程

```
prompt | model | parser
    ↓
prompt.__or__(model) → RunnableSequence(prompt, model)  # steps=[prompt, model]
    ↓
(prompt|model).__or__(parser) → 调用 RunnableSequence.__or__
    ↓
RunnableSequence.__init__ 收到 (RunnableSequence, parser)
    ↓ 扁平化！
    first=prompt, middle=[model], last=parser

invoke:  for step in [prompt, model, parser]:
              input = step.invoke(input, child_config)
```

### 关键设计点

| 设计 | 位置 | 好处 |
|------|------|------|
| 5 种 `other` 类型联合 | L621-625 | callable/dict/generator 自动适配 |
| `coerce_to_runnable` | L6489 | 4 分支自动识别+转换 |
| 嵌套展平 | L3113-3114 | `(a\|b)\|(c\|d)` = `[a,b,c,d]` |
| Sequence 覆写 `__or__` | L3254 | 两 Sequence 拼接时合并 steps |
| `__ror__` | L640 | `dict \| runnable` 也合法 |
| dict → RunnableParallel | L6507-6508 | `a \| {"x": b, "y": c}` = 串行后并行 |


    yield from final_pipeline
```
前一步的输出 chunk 直接流入下一步的 `transform`，形成生产者-消费者链。

**4. 扁平化**：`(a|b)|(c|d)` → `RunnableSequence([a,b,c,d])`，不会嵌套。

**5. 装饰模式**：`with_retry`/`with_fallbacks`/`bind` 等返回**新对象**，不修改原 Runnable。










