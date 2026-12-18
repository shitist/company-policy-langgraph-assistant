# Company Policy RAG Assistant

面向制度检索、引用式回答、短期多轮追问和来源追溯的 Policy RAG Assistant。

语言版本：[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

本项目已整合替代此前的 [Company Policy RAG Assistant](https://github.com/shitist/company-policy-rag-assistant) 仓库（旧仓已归档），在保留原有 RAG 基础的同时加入 LangChain / LangGraph 编排和多轮追问能力。

> **旧版在线 Demo 说明：** [Hugging Face Space](https://huggingface.co/spaces/Boatlee/company-policy-rag-assistant) 当前保留的是早期 v1 线性 RAG 旧版快照，不包含本仓库中的 LangGraph 工作流、短期记忆与完整三语界面。

## 项目概述

Company Policy RAG Assistant 是一个基于 LangChain 组件与 LangGraph 编排的轻量级 Hybrid Retrieval-Augmented Generation 实现，覆盖制度检索、引用式回答、来源追溯、metadata 筛选，以及同一对话线程内的上下文追问。项目围绕企业内部治理常见文档类型展开，包括 AI 工具使用、SNS 运营、信息安全、版权素材处理、隐私保护、费用规则和事故应对。

本仓库中的 **Hybrid RAG** 指多语言语义检索、metadata filtering 与受控生成/校验图的组合。目前没有实现 BM25 与向量分数融合，也不是开放式自主 Agent loop。LangGraph 的作用是让决策路径有边界、可检查，并能在 UI 中查看 trace。

仓库中的示例文档为虚构内容，不包含真实公司数据，方便在公开环境中安全查看 RAG 产品流程和工程结构。

这个项目展示：

- 带文档级 metadata 的 Markdown policy corpus。
- 文档加载、chunk 切分、embedding 和 Chroma 向量索引。
- 基于 category 与 role / department 的 metadata filter。
- 带 evidence grading、一次 query rewrite 和 citation validation 的受控 LangGraph 工作流。
- 基于 `thread_id` 的短期多轮记忆和上下文追问。
- 不暴露模型隐藏推理的结构化 workflow trace。
- 带 citation 的 grounded answer。
- 检索原文 chunk 和 metadata 展示。
- 无 API key 也能稳定 walkthrough 的 mock mode。
- 支持 English、简体中文、日本語 的完整界面切换与独立回答语言选择。
- 可选 Gemini generation provider。
- 检索上下文不足时的拒答行为。

## 数据处理

- 仓库中的文档是虚构示例。
- 真实公司名、内部流程、客户名、talent 名称、文件名、截图和保密术语不包含在内。
- 示例文档使用通用制度语言和 public-safe metadata。
- Role 和 department filter 用于展示检索行为；生产级授权应由独立 access-control layer 处理。
- 当可用依据不足时，助手会按选择的回答语言拒答。

## 多语言行为

**Interface language** 会在 English、简体中文、日本語之间切换整套 Streamlit 界面。

独立的回答语言选项用于控制生成结果：

- `Auto-detect from question`
- `English`
- `简体中文`
- `日本語`

Mock mode 下，固定回答和拒答文案都会跟随所选语言。启用 Gemini 时，prompt 会要求模型使用所选语言回答，并且只基于检索到的 policy context。默认 embedding 模型使用多语言模型：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`。

拒答文案：

- English: `The current knowledge base does not contain enough evidence to answer this question.`
- 简体中文: `当前知识库没有足够依据回答这个问题。`
- 日本語: `現在のナレッジベースには、この質問に回答するための十分な根拠がありません。`

## 架构

```mermaid
flowchart TD
    A["Markdown Policy Documents"] --> B["Heading-aware Chunking"]
    B --> C["LangChain Documents + Local Embeddings"]
    C --> D["LangChain Chroma V2"]
    E["Streamlit Chat UI"] --> F["LangGraph StateGraph"]
    G["InMemorySaver + thread_id"] -. "短期记忆" .-> F
    F --> H["Contextualize Question"]
    H --> I["Retrieve from Chroma"]
    D --> I
    I --> J{"Evidence sufficient?"}
    J -- "首次不足" --> K["Rewrite Query Once"]
    K --> I
    J -- "重试后仍不足" --> L["Localized Refusal"]
    J -- "足够" --> M["Mock or Gemini Generation"]
    M --> N{"Citation / grounding valid?"}
    N -- "首次失败" --> O["Regenerate Once"]
    O --> N
    N -- "再次失败" --> L
    N -- "通过" --> P["Answer + Citations + Trace"]
    L --> E
    P --> E
```

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

浏览器打开 `http://localhost:8501`。侧边栏可调整检索范围、Top-k、生成 provider 和回答语言；政策文档发生变化后再重建索引。

首次运行时，在侧边栏点击 **Initialize local RAG**，下载 embedding 模型并构建 Chroma 索引。两者就绪后即可提问。

没有 Gemini API key 也可以运行。未配置 key 时，同一张 LangGraph 会使用确定性的 mock grading、rewrite 和 generation 节点。Mock generation 会结合当前追问的新条件和本轮检索到的政策证据生成已覆盖场景的回答；开放式判断能力仍限定在内置政策主题。

## 可选 Gemini 配置

复制环境变量样例：

```powershell
Copy-Item .env.example .env
```

设置：

```text
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash
```

Gemini 是可选 provider。当前工作流已验证 `gemini-3.5-flash`；启用后只发送当前问题、有限对话上下文和检索到的示例文档 chunks。

## 示例问题

- 可以使用 AI 工具起草对外发布的 SNS 文案吗？
- 可以复用粉丝投稿的插画制作活动素材吗？
- 传闻涉及艺人隐私时，员工应该如何处理？
- 报销申请需要提供哪些信息？
- 发生公开舆情事件时，第一步应该做什么？

## 文档集

内置 corpus 包含 8 份 policy-style documents：

- AI Tool Usage Policy
- SNS Operations Guideline
- Information Security Policy
- Copyright Material Policy
- Talent Privacy Protection Policy
- Fan Content Usage Policy
- Expense Policy
- Public Incident Response Manual

每份文档都使用虚构示例和通用制度语言。

## Metadata Schema

每个 chunk 存储：

- `doc_id`
- `doc_title`
- `category`
- `source_file`
- `section_id`
- `section_title`
- `chunk_id`
- `chunk_index`
- `role_tags`
- `department_tags`
- `version`
- `effective_date`
- `language`
- `confidentiality`
- `keywords`

## Evaluation Samples

`eval/` 文件夹包含轻量级 evaluation examples：

- `policy_questions.jsonl`
- `expected_sources.jsonl`
- `conversation_questions.jsonl`

这些文件用于展示验证思路：

- 预期来源是否出现在 top-k 检索结果中。
- 回答是否包含 citation。
- out-of-scope 问题是否触发拒答。
- metadata filter 是否改变检索结果。
- 同一线程内的追问是否保留正确政策主题。
- 新线程是否与旧线程上下文隔离。
- 三种 UI 语言下的同义问题是否解析到同一政策主题。

安装 `requirements-dev.txt` 后，可用 `python -m pytest -q` 运行自动化测试。

后续可以扩展更多问题、retrieval metrics 和 answer-quality review。

## 仓库边界

这个仓库将若干生产化模块留在 sample implementation 之外：

- Google Drive、Slack、Confluence、Notion 或内部文件系统的 live connector。
- 真实公司文档、截图、名称和运营细节。
- 登录、授权、审计日志和 enforcement layer。
- 开放式 agent loop 和外部写操作工具。
- 多租户 SaaS 包装。
- 强制云端部署。
- 强制真实 LLM API 接入。

## 项目结构

```text
company-policy-langgraph-assistant/
README.md
README.zh-CN.md
README.ja.md
app.py
requirements.txt
requirements-dev.txt
.env.example
.gitignore

data/
policies/
01_ai_tool_policy.md
02_sns_guideline.md
03_information_security_policy.md
04_copyright_material_policy.md
05_privacy_policy.md
06_fan_content_policy.md
07_expense_policy.md
08_incident_response_manual.md

src/
load_docs.py
chunk_docs.py
build_index.py
download_embedding.py
retrieve.py
generate.py
prompts.py
mock_responses.py
schemas.py
ui_i18n.py
workflow.py

eval/
policy_questions.jsonl
expected_sources.jsonl
conversation_questions.jsonl

tests/
test_app.py
test_conversations.py
test_embedding_cache.py
test_retrieval.py
test_ui_i18n.py
test_workflow.py

docs/
architecture.mmd
screenshots/
```

## License

MIT License. See [LICENSE](LICENSE).
