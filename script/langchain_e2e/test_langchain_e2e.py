"""
End-to-end verification using real LangChain provider SDKs against RelayX's Go mock gateway.

Install dependencies:
    pip install -r ./script/langchain_e2e/requirements.txt

Start the Go server first:
    go run ./examples/mock_gateway

Then run this script:
    python ./script/langchain_e2e/test_langchain_e2e.py
"""

from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

BASE = os.environ.get("RELAYX_BASE_URL", "http://127.0.0.1:8080")
TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"22C sunny in {city}"


def make_client(protocol: str, upstream: str):
    headers = {"X-Mock-Upstream": upstream}
    if protocol == "openai_chat":
        return ChatOpenAI(
            model="gpt-5",
            api_key="sk-relayx-mock",
            base_url=f"{BASE}/v1",
            default_headers=headers,
            use_responses_api=False,
            stream_usage=True,
        )
    if protocol == "openai_responses":
        return ChatOpenAI(
            model="gpt-5",
            api_key="sk-relayx-mock",
            base_url=f"{BASE}/v1",
            default_headers=headers,
            use_responses_api=True,
        )
    if protocol == "anthropic":
        return ChatAnthropic(
            model="claude-sonnet-4-5",
            api_key="sk-ant-relayx-mock",
            base_url=BASE,
            default_headers=headers,
            max_tokens=1024,
        )
    if protocol == "gemini":
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key="AIza-relayx-mock",
            base_url=BASE,
            additional_headers=headers,
        )
    raise ValueError(f"unknown protocol: {protocol}")


def extract_text(msg) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content)


def run_case(client_proto: str, upstream_proto: str):
    print(f"\n=== [{client_proto}] ---> (mock upstream: {upstream_proto}) ===")
    llm = make_client(client_proto, upstream_proto)
    expected_tag = f"[relayx {client_proto}->{upstream_proto}]"

    # 1. Non-streaming text invoke
    msgs = [
        SystemMessage(content="You are a concise assistant."),
        HumanMessage(content="Hello RelayX!"),
    ]
    resp = llm.invoke(msgs)
    text = extract_text(resp)
    assert expected_tag in text and "Hello RelayX!" in text, f"unexpected invoke text: {text!r}"
    print(f"  [invoke] OK | text={text!r} | usage={resp.usage_metadata}")

    # 2. Streaming invoke
    streamed = []
    for chunk in llm.stream(msgs):
        streamed.append(extract_text(chunk))
    full_stream = "".join(streamed)
    assert expected_tag in full_stream and "Hello RelayX!" in full_stream, f"unexpected stream text: {full_stream!r}"
    print(f"  [stream] OK | chunks={len(streamed)} | text={full_stream!r}")

    # 3. Tool calling (invoke + stream)
    llm_tools = llm.bind_tools([get_weather])
    tool_resp = llm_tools.invoke([HumanMessage(content="Weather in Tokyo?")])
    assert tool_resp.tool_calls, f"expected tool_calls, got: {tool_resp}"
    tc = tool_resp.tool_calls[0]
    assert tc["name"] == "get_weather" and tc["args"].get("city") == "Tokyo", f"bad tool call: {tc}"
    print(f"  [tools]  OK | call={tc}")

    # 4. Multimodal image input (base64 data URL)
    mm_msg = HumanMessage(
        content=[
            {"type": "text", "text": "Describe this pixel"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
        ]
    )
    mm_resp = llm.invoke([mm_msg])
    mm_text = extract_text(mm_resp)
    assert "media=1" in mm_text, f"expected media=1 in reply, got: {mm_text!r}"
    print(f"  [image]  OK | text={mm_text!r}")


def main() -> int:
    # Exercise all 12 cross-protocol pairs across all 4 LangChain SDKs
    matrix = [
        ("openai_chat", "openai_responses"),
        ("openai_chat", "anthropic"),
        ("openai_chat", "gemini"),
        ("openai_responses", "openai_chat"),
        ("openai_responses", "anthropic"),
        ("openai_responses", "gemini"),
        ("anthropic", "openai_chat"),
        ("anthropic", "openai_responses"),
        ("anthropic", "gemini"),
        ("gemini", "openai_chat"),
        ("gemini", "openai_responses"),
        ("gemini", "anthropic"),
    ]
    for client_proto, upstream_proto in matrix:
        run_case(client_proto, upstream_proto)

    print(f"\nALL {len(matrix)} CROSS-PROTOCOL REAL-SDK CASES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
