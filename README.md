# RelayX

RelayX 是一个专注于 **LLM 协议转换** 的高性能、零依赖 Go 模块，支持在四种主流大模型协议之间双向转换 **请求、非流式响应、流式 SSE 事件**：

- **OpenAI Chat Completions** (`ir.ProtocolOpenAIChat` — `POST /v1/chat/completions`)
- **OpenAI Responses** (`ir.ProtocolOpenAIResponses` — `POST /v1/responses`)
- **Anthropic Messages** (`ir.ProtocolAnthropic` — `POST /v1/messages`)
- **Google Gemini `generateContent`** (`ir.ProtocolGemini` — `:generateContent` / `:streamGenerateContent`)

RelayX **只做协议建模与转换**，不包含 HTTP 传输、鉴权、路由或计费逻辑，可直接嵌入任意 Go 网关、代理或 SDK。

---

## 核心设计

### 1. 超集语义中间层（Canonical Superset IR）

传统协议转换器常以 OpenAI Chat Completions 作为内部中转格式（两跳转换），但 Chat Completions 是四种协议中语义表达力最弱的——经过它中转会不可避免地丢失思考签名（`signature`）、精确 `budget_tokens`、多段缓存断点、结构化引用、自定义/托管工具定义等信息。

RelayX 使用**能力超集 IR**（`package ir`）：

```text
任意源协议 ──Decode──▶ Canonical Superset IR ──Encode──▶ 任意目标协议
```

- **线性复杂度 $O(N)$**：每种协议只需实现 1 套 `Decode` + `Encode`（请求、非流式、流式各自解耦），任意两两组合自动打通。
- **语义保真，零静默丢弃**：
  - 协议共有的语义（文本、多轮对话、思考/推理文本与预算、签名、函数/自定义工具调用、结构化输出、Web Search、精确 Usage）在 `ir` 中以第一等强类型字段表达。
  - 仅个别协议独有的字段（如 Gemini `safetySettings`、Anthropic `cache_control`、OpenAI `service_tier`/`store`/`previous_response_id`）保留在强类型扩展槽中；目标协议物理上不存在对应语义时，统一产出结构化 `ir.Diagnostic`，配合 `LossPolicy`（`allow` / `safe` / `strict`）决定放行还是直接拦截。

### 2. 流式与非流式彻底分离 + 对象池化

每个协议独立分包，目录结构完全对称：

```text
relayx/
├── relayx.go                     # 顶层入口：ConvertRequest / ConvertRequestBytes / ConvertResponse / ConvertResponseBytes
├── stream.go                     # 流式入口：NewStreamConverter -> Push / PushBytes / Finalize / FinalizeBytes / Close
├── registry.go                   # 协议注册表（支持自定义扩展）
├── builtin.go                    # 自动注册内置四大协议
├── codec/                        # 可插拔 JSON 编解码器（默认 stdlib，可热替换 sonic / go-json）
├── ir/                           # 超集语义中间层（零厂商包依赖）
│   ├── protocol.go               # 协议枚举
│   ├── request.go                # 请求 IR（Messages / System / Tools / Reasoning / OutputFormat / Extensions）
│   ├── content.go                # 强类型块模型（Text / Thinking / RedactedThinking / ToolCall / ToolResult 等）
│   ├── tool.go                   # Function / Custom / WebSearch / HostedTool + ToolSessionState
│   ├── media.go                  # 多模态抽象与 MediaResolver 钩子
│   ├── response.go               # 非流式响应 IR + StopReason + Usage
│   ├── stream.go                 # 统一流式事件 IR
│   └── diagnostic.go             # 结构化诊断与 LossPolicy
├── protocol/
│   ├── protocol.go               # Adapter / RequestCodec / ResponseCodec / StreamDecoder / StreamEncoder
│   ├── openai/
│   │   ├── common.go             # OpenAI 公共 TokenDetails 与 FinishReason 映射
│   │   ├── chat/                 # types_{request,response,stream}.go + request/response/stream_{decode,encode}.go
│   │   └── responses/            # 同上对称 7 文件结构
│   ├── anthropic/                # 同上对称 7 文件结构
│   └── gemini/                   # 同上对称 7 文件结构
├── examples/                     # 可直接运行的使用样例
├── tests/                        # 4×4 全矩阵测试 + 往返保真测试 + Benchmark
└── docs/references/              # 四大协议官方文档离线快照
```

**池化设计**：
- 非流式转换上下文（`ConvertContext` / `Options` / `DiagnosticCollector`）内置 `sync.Pool` 复用。
- 流式转换器 `StreamConverter` 以及四个协议的 `StreamDecoder` / `StreamEncoder` 全部内置 `sync.Pool` + 热路径复用缓冲（`eventBuf`、`chunk` 解码槽、`scratch` 序列化槽），调用方只需在流结束时 `defer conv.Close()` 即可回收全部状态机对象。

---

## 快速开始

要求 Go 1.26+。

### 1. 强类型 DTO 转换（OpenAI Chat → Anthropic Messages）

```go
res, err := relayx.ConvertRequest(
    ctx,
    ir.ProtocolOpenAIChat,
    ir.ProtocolAnthropic,
    chatReq,
    nil,
)
if err != nil {
    return err
}
claudeReq := res.Value.(*anthropic.Request)
```

### 2. 原始 JSON Bytes 直转（网关最常用）

```go
res, err := relayx.ConvertRequestBytes(
    ctx,
    ir.ProtocolAnthropic,
    ir.ProtocolGemini,
    rawJSONBytes,
    &relayx.Options{
        Model:      "gemini-2.5-pro",
        LossPolicy: ir.LossPolicySafe,
    },
)
// res.Data 即为可直接发往上游的 JSON []byte
// res.Diagnostics 包含全部调整或协议差异说明
```

### 3. 非流式响应转换

```go
res, err := relayx.ConvertResponseBytes(
    ctx,
    ir.ProtocolAnthropic,
    ir.ProtocolOpenAIResponses,
    upstreamRespBytes,
    nil,
)
// res.Data: 目标协议响应 JSON
// res.Usage: 统一规范化后的 Usage（含 CacheRead / CacheWrite 5m & 1h / ReasoningTokens）
```

### 4. 流式 SSE 转换（配合池化回收）

```go
conv, err := relayx.NewStreamConverter(
    ir.ProtocolOpenAIChat,
    ir.ProtocolAnthropic,
    &relayx.Options{
        StreamID:           "msg_01",
        StreamModel:        "claude-sonnet-4-5",
        StreamIncludeUsage: true,
        EmitSequenceNumber: true, // 目标为 OpenAI Responses 时输出 sequence_number
    },
)
if err != nil {
    return err
}
defer conv.Close() // 归还 StreamConverter 及底层 Decoder/Encoder 至 sync.Pool

for _, sseData := range upstreamChunks {
    frames, err := conv.PushBytes(ctx, sseData)
    if err != nil {
        return err
    }
    for _, f := range frames {
        // f.Event（Anthropic/Responses 有值，Chat/Gemini 为空），f.Data 为 JSON 字节
        writeSSE(f.Event, f.Data)
    }
}

tail, err := conv.FinalizeBytes(ctx)
for _, f := range tail {
    writeSSE(f.Event, f.Data)
}
usage := conv.Usage()
```

### 5. 替换高性能 JSON 引擎（可选）

RelayX 核心零第三方依赖，默认使用 `encoding/json`。宿主可在初始化时注入 `sonic`、`go-json` 等引擎：

```go
codec.SetJSONCodec(mySonicCodec)
```

---

## 损耗策略（LossPolicy）

| 策略 | 行为 |
|---|---|
| `ir.LossPolicyAllow`（默认） | 完成转换，所有差异写入 `res.Diagnostics` |
| `ir.LossPolicySafe` | 请求阶段遇到 `SeverityError`（语义/工具丢失）时返回 `*ir.ConversionLossError` |
| `ir.LossPolicyStrict` | 请求阶段遇到任意 `SeverityWarning` 或 `SeverityError` 即返回 `*ir.ConversionLossError` |

---

## 运行样例与测试

在 `relayx/` 目录下执行：

```bash
# 运行全部 4×4 矩阵测试（含竞态检测）
go test -race -v ./...

# 运行性能基准
go test -run NONE -bench . -benchmem ./tests

# 运行可执行的转换样例
go run ./examples/request_typed
go run ./examples/request_bytes
go run ./examples/response_convert
go run ./examples/stream_sse
go run ./examples/loss_policy
go run ./examples/multimodal

# 启动本地 Mock 网关，配合 LangChain 真 SDK 端到端联调（4×3 全跨协议）
go run ./examples/mock_gateway
# 另开终端安装依赖并执行：
pip install -r ./script/langchain_e2e/requirements.txt
python ./script/langchain_e2e/test_langchain_e2e.py
```

---

## 性能基准（Benchmark）

测试环境：`Go 1.26.10` · `windows/amd64` · `Intel(R) Core(TM) i7-14650HX` · 默认标准库 `encoding/json`（未启用第三方 SIMD JSON 库）。
复现命令：`go test -run NONE -bench . -benchmem ./tests`

### 请求转换（含 System + 多轮历史 + Thinking + Function Tool + Web Search）

> **模式说明**：
> - **`Typed DTO`**（对应 `ConvertRequest`）：输入和输出都是已经构建好的 Go 强类型结构体（不含 JSON 反序列化与序列化），反映**纯协议字段映射与 IR 转换本身的开销**，适合宿主已经解析出结构体、或需要二次修改字段的场景。
> - **`JSON Bytes`**（对应 `ConvertRequestBytes`）：输入原始 HTTP Body `[]byte`、直接输出目标协议 JSON `[]byte`（包含完整 `JSON Unmarshal → IR 转换 → JSON Marshal` 全链路），反映**网关透传代理时的真实端到端开销**。

| 场景 | 模式 | 耗时 (ns/op) | 内存 (B/op) | 分配次数 (allocs/op) |
|---|---|---:|---:|---:|
| OpenAI Chat → Anthropic | Typed DTO | **2,829 ns** (2.8 µs) | 6,784 B | 49 |
| OpenAI Chat → Anthropic | JSON Bytes | **17,503 ns** (17.5 µs) | 12,683 B | 117 |
| OpenAI Responses → Anthropic | Typed DTO | **3,900 ns** (3.9 µs) | 7,017 B | 49 |
| OpenAI Responses → Anthropic | JSON Bytes | **21,521 ns** (21.5 µs) | 14,750 B | 131 |
| Anthropic → Gemini（直转无中转） | Typed DTO | **4,058 ns** (4.1 µs) | 5,845 B | 49 |
| Anthropic → Gemini（直转无中转） | JSON Bytes | **20,600 ns** (20.6 µs) | 14,101 B | 144 |
| Gemini → OpenAI Responses | Typed DTO | **5,781 ns** (5.8 µs) | 8,549 B | 57 |
| Gemini → OpenAI Responses | JSON Bytes | **24,546 ns** (24.5 µs) | 14,131 B | 130 |

### 完整流式会话转换（Thinking + Text + 分片 Tool Call + Usage + Finalize，开启池化）

| 源协议 → 目标协议 | 整条流总耗时 (ns/op) | 整条流总内存 (B/op) | 总分配次数 (allocs/op) |
|---|---:|---:|---:|
| OpenAI Chat → OpenAI Responses | **30,835 ns** (30.8 µs) | 17,677 B | 183 |
| Anthropic → OpenAI Chat | **24,779 ns** (24.8 µs) | 12,276 B | 207 |
| Anthropic → Gemini | **22,612 ns** (22.6 µs) | 10,939 B | 196 |
| Gemini → Anthropic | **17,257 ns** (17.3 µs) | 8,775 B | 141 |

> 注：以上数据为标准库 `encoding/json` 基线（其中超过 65% 的分配来自标准库 JSON 反射编解码）。宿主通过 `codec.SetJSONCodec` 接入 `sonic` / `go-json` 等引擎后，Bytes 端到端和流式延迟还可进一步大幅下降。

---

## 许可证

本项目遵循 [MIT License](./LICENSE)。
