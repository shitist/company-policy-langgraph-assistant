# Company Policy RAG Assistant

Policy search with retrieval, citations, short-term conversation memory, and source inspection.

Languages: [English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

This project supersedes and consolidates the earlier [Company Policy RAG Assistant](https://github.com/shitist/company-policy-rag-assistant) repository (now archived), retaining its RAG foundation while adding LangChain / LangGraph orchestration and conversational follow-up.

> **Legacy Live Demo:** The [Hugging Face Space demo](https://huggingface.co/spaces/Boatlee/company-policy-rag-assistant) hosts the earlier v1 linear-RAG snapshot kept for reference; it does not include the LangGraph workflow, short-term memory, or full trilingual UI in this repository.

## Overview

Company Policy RAG Assistant is a lightweight Hybrid Retrieval-Augmented Generation implementation built with LangChain components and LangGraph orchestration. It supports policy search, citation-grounded answering, source inspection, metadata-based retrieval, and follow-up questions within the same conversation thread. The knowledge base covers internal-governance style documents such as AI tool usage, SNS operations, information security, copyright material handling, privacy protection, expense rules, and incident response.

In this repository, **Hybrid RAG** means multilingual semantic retrieval combined with metadata filtering and a bounded generation / validation graph. It does not yet implement BM25-vector score fusion or an open-ended autonomous agent loop. LangGraph is used to make the decision path explicit, bounded, and inspectable.

The repository is designed so the RAG flow can be reviewed safely. The bundled sample documents are fictional and contain no real company data.

The project demonstrates:

- A Markdown policy corpus with document-level metadata.
- Document loading, chunking, embedding, and Chroma indexing.
- Metadata filters for category and role / department.
- A bounded LangGraph workflow with evidence grading, one query rewrite, and citation validation.
- Thread-scoped short-term memory for contextual follow-up questions.
- A structured workflow trace without exposing hidden model reasoning.
- Retrieval-grounded answers with citations.
- Source chunk and metadata inspection.
- Mock mode for repeatable walkthroughs without an API key.
- Full UI switching and independent answer-language selection for English, Simplified Chinese, and Japanese.
- Optional Gemini generation provider.
- Refusal behavior when the retrieved context is insufficient.

## Data Handling

- The bundled documents are fictional examples for this repository.
- Real company names, internal workflows, customer names, talent names, file names, screenshots, and confidential terminology are not included.
- The sample documents use generic policy language and public-safe metadata.
- Role and department filters demonstrate retrieval behavior. Production authorization would belong in a separate access-control layer.
- When the available evidence is insufficient, the assistant refuses in the selected answer language.

## Multilingual Behavior

The **Interface language** selector switches the complete Streamlit UI between English, Simplified Chinese, and Japanese.

The separate answer-language selector controls generated answers:

- `Auto-detect from question`
- `English`
- `简体中文`
- `日本語`

In mock mode, fixed answers and refusal messages follow the selected language. With Gemini enabled, the prompt instructs the model to answer in the selected language and to use only retrieved policy context. The default embedding model is multilingual: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

Refusal messages:

- English: `The current knowledge base does not contain enough evidence to answer this question.`
- 简体中文: `当前知识库没有足够依据回答这个问题。`
- 日本語: `現在のナレッジベースには、この質問に回答するための十分な根拠がありません。`

## Architecture

```mermaid
flowchart TD
    A["Markdown Policy Documents"] --> B["Heading-aware Chunking"]
    B --> C["LangChain Documents + Local Embeddings"]
    C --> D["LangChain Chroma V2"]
    E["Streamlit Chat UI"] --> F["LangGraph StateGraph"]
    G["InMemorySaver + thread_id"] -. "Short-term memory" .-> F
    F --> H["Contextualize Question"]
    H --> I["Retrieve from Chroma"]
    D --> I
    I --> J{"Evidence sufficient?"}
    J -- "No, first attempt" --> K["Rewrite Query Once"]
    K --> I
    J -- "No, after retry" --> L["Localized Refusal"]
    J -- "Yes" --> M["Mock or Gemini Generation"]
    M --> N{"Citation / grounding valid?"}
    N -- "No, first attempt" --> O["Regenerate Once"]
    O --> N
    N -- "No, after retry" --> L
    N -- "Yes" --> P["Answer + Citations + Trace"]
    L --> E
    P --> E
```

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

The sidebar controls retrieval filters, Top-k, generation provider, and answer language. Rebuild the index only after policy documents or their metadata change.

On the first run, use **Initialize local RAG** in the sidebar to download the embedding model and build the Chroma index. Questions become available after both are ready.

The app works without a Gemini API key. If no key is configured, the same LangGraph workflow runs with deterministic mock implementations for grading, rewriting, and generation. Mock generation uses the current-turn condition plus retrieved policy evidence for supported scenarios; its open-ended reasoning remains intentionally limited to the bundled policy topics.

## Optional Gemini Setup

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Set:

```text
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash
```

Gemini is optional. `gemini-3.5-flash` was verified with the current workflow; model availability can change, so the model name remains configurable. When enabled, only the current question, limited conversation context, and retrieved chunks from the bundled sample documents are sent to the provider.

## Example Questions

- Can I use an AI tool to draft external social media copy?
- Can we reuse fan-submitted artwork in a campaign?
- What should staff do if a rumor includes private talent information?
- What information is required for a reimbursement request?
- What is the first response step during a public incident?

## Policy Document Set

The bundled corpus includes eight policy-style documents:

- AI Tool Usage Policy
- SNS Operations Guideline
- Information Security Policy
- Copyright Material Policy
- Talent Privacy Protection Policy
- Fan Content Usage Policy
- Expense Policy
- Public Incident Response Manual

Each document uses fictional examples and generic policy language.

## Metadata Schema

Each chunk stores:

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

The `eval/` folder contains lightweight evaluation examples:

- `policy_questions.jsonl`
- `expected_sources.jsonl`
- `conversation_questions.jsonl`

These files show the intended validation approach:

- Expected source appears in top-k retrieval.
- Answer includes citations.
- Out-of-scope questions trigger refusal.
- Metadata filters change retrieval results.
- Follow-up questions retain the correct policy topic within one thread.
- A new thread does not inherit earlier context.
- The same multilingual sample question resolves to the same policy topic in all three UI languages.
- Embedding download remains an explicit initialization step instead of starting from the first query.

Run the automated suite with `python -m pytest -q` after installing `requirements-dev.txt`.

The evaluation set can be expanded with more questions, retrieval metrics, and answer-quality review.

## Repository Boundaries

The repository keeps several production concerns outside the sample implementation:

- Live connectors to Google Drive, Slack, Confluence, Notion, or internal file servers.
- Real company documents, screenshots, names, and operational details.
- Login, authorization, audit logging, and enforcement layers.
- Open-ended agent loops and external action tools.
- Multi-tenant SaaS packaging.
- Mandatory cloud deployment.
- Mandatory LLM API access.

## Repository Structure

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
