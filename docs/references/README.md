# 协议参考文档索引

本目录存放 RelayX 支持的四种 LLM 协议的官方规范离线快照（Markdown 格式），用于协议字段核对、流式事件状态机校验以及排查跨协议转换边界行为。

> 存档日期：2026-12-23
>
> 说明：各官方站点均提供原生 Markdown 入口（OpenAI 与 Anthropic 末尾加 `.md`，Gemini 末尾加 `.md.txt` 或直接访问 `aistudio.google.com/...md`）。其中 `platform.openai.com/docs/api-reference/chat` 已重定向至 `developers.openai.com`，因此实际抓取的是新站对应的完整 Markdown 端点。

---

## 目录结构

```text
docs/references/
├── README.md
├── openai-chat/
│   ├── chat-completions-api-reference.md     # Chat Completions 完整 API 参考（请求、非流式响应、Chunk 对象）
│   └── text-generation-guide.md              # 文本生成使用指南
├── openai-responses/
│   ├── responses-create-api-reference.md     # POST /v1/responses 请求与响应完整参考
│   ├── responses-streaming-events.md         # Responses 流式 SSE 事件完整规范
│   └── migrate-to-responses-guide.md         # Chat Completions → Responses 迁移对比指南
├── anthropic-messages/
│   ├── messages-api-reference.md             # POST /v1/messages 完整 API 参考
│   ├── working-with-messages-zh.md           # 使用 Messages API 指南（中文）
│   └── streaming-messages.md                 # Messages 流式 SSE 事件生命周期规范
└── gemini-generate-content/
    ├── generate-content-api-reference.md     # generateContent / streamGenerateContent 完整 API 参考
    └── text-generation-guide.md              # Gemini 文本生成使用指南
```

---

## 各协议规范源头与 RelayX 代码映射

RelayX 采用「超集 IR (`ir/`) + 按协议独立分包 (`protocol/`)」架构，所有协议平等接入 `ir`，不再经由 OpenAI Chat Completions 中转。

### 1. OpenAI Chat Completions (`ir.ProtocolOpenAIChat`)

OpenAI 的经典对话接口（`POST /v1/chat/completions`）。

| 本地文件 | 官方源地址 | 实际抓取地址 | 说明 |
|---|---|---|---|
| [chat-completions-api-reference.md](./openai-chat/chat-completions-api-reference.md) | https://platform.openai.com/docs/api-reference/chat | https://developers.openai.com/api/reference/resources/chat/subresources/completions.md | 完整资源参考，覆盖请求、非流式响应与流式 Chunk |
| [text-generation-guide.md](./openai-chat/text-generation-guide.md) | https://platform.openai.com/docs/guides/text?api-mode=chat | https://developers.openai.com/api/docs/guides/text.md | 文本生成与对话用法指南 |

对应代码：`protocol/openai/chat/`（`types_{request,response,stream}.go`、`request.go`、`response.go`、`stream_{decode,encode}.go`）与公共定义 `protocol/openai/common.go`。

---

### 2. OpenAI Responses (`ir.ProtocolOpenAIResponses`)

OpenAI 新一代接口（`POST /v1/responses`），面向 Agent、状态化输入项与复杂托管/自定义工具编排。

| 本地文件 | 官方源地址 | 实际抓取地址 | 说明 |
|---|---|---|---|
| [responses-create-api-reference.md](./openai-responses/responses-create-api-reference.md) | https://developers.openai.com/api/reference/resources/responses/methods/create | https://developers.openai.com/api/reference/resources/responses/methods/create.md | `POST /responses` 请求参数与响应结构 |
| [responses-streaming-events.md](./openai-responses/responses-streaming-events.md) | https://developers.openai.com/api/reference/resources/responses/streaming-events | https://developers.openai.com/api/reference/resources/responses/streaming-events.md | 全部 SSE 事件类型与 `sequence_number` 契约 |
| [migrate-to-responses-guide.md](./openai-responses/migrate-to-responses-guide.md) | https://developers.openai.com/api/docs/guides/migrate-to-responses | https://developers.openai.com/api/docs/guides/migrate-to-responses.md | Chat Completions 与 Responses 字段及语义对照 |

对应代码：`protocol/openai/responses/` 与公共定义 `protocol/openai/common.go`。

---

### 3. Anthropic Messages (`ir.ProtocolAnthropic`)

Claude 官方对话接口（`POST /v1/messages`），显式区分 `system`、内容块（text / thinking / redacted_thinking / tool_use / tool_result）与缓存控制。

| 本地文件 | 官方源地址 | 实际抓取地址 | 说明 |
|---|---|---|---|
| [messages-api-reference.md](./anthropic-messages/messages-api-reference.md) | https://platform.claude.com/docs/en/api/messages | https://platform.claude.com/docs/en/api/messages.md | `POST /v1/messages` 完整请求/响应字段规范 |
| [working-with-messages-zh.md](./anthropic-messages/working-with-messages-zh.md) | https://platform.claude.com/docs/zh-CN/build-with-claude/working-with-messages | https://platform.claude.com/docs/zh-CN/build-with-claude/working-with-messages.md | Messages API 使用指南（中文） |
| [streaming-messages.md](./anthropic-messages/streaming-messages.md) | https://platform.claude.com/docs/en/api/messages-streaming | https://platform.claude.com/docs/en/build-with-claude/streaming.md | SSE 事件生命周期（`message_start` / `content_block_*` / `message_delta` / `message_stop`） |

对应代码：`protocol/anthropic/`。

---

### 4. Gemini `generateContent` (`ir.ProtocolGemini`)

Google Gemini API（`POST /v1beta/models/{model}:generateContent` / `:streamGenerateContent`），模型名位于路径中，包含 `contents`、`systemInstruction`、`generationConfig`、`tools` 与 `groundingMetadata`。

| 本地文件 | 官方源地址 | 实际抓取地址 | 说明 |
|---|---|---|---|
| [generate-content-api-reference.md](./gemini-generate-content/generate-content-api-reference.md) | https://ai.google.dev/api/generate-content | https://ai.google.dev/api/generate-content.md.txt | `generateContent` / `streamGenerateContent` 完整 API 参考（重定向至 `aistudio.google.com/api-reference/generate-content.md`） |
| [text-generation-guide.md](./gemini-generate-content/text-generation-guide.md) | https://ai.google.dev/gemini-api/docs/text-generation | https://ai.google.dev/gemini-api/docs/text-generation.md.txt | 文本生成、多轮对话、流式与思考模式指南 |

对应代码：`protocol/gemini/`。

---

## 更新方式

如需同步最新官方文档，可重新拉取上述「实际抓取地址」覆盖对应文件；各站点同时提供全站索引便于按需扩展：

- OpenAI：`https://developers.openai.com/llms.txt`
- Anthropic：`https://platform.claude.com/llms.txt`
- Gemini：`https://aistudio.google.com/llms.txt`
