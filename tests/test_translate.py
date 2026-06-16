import pytest

from codex_api.config import Settings
from codex_api.translate import (
    UpstreamStreamError,
    aggregate_chat_message,
    chat_to_responses,
    collect_final_response,
    iter_chat_chunks,
    normalize_responses_body,
)
from codex_api.upstream import iter_sse, parse_sse_events

SETTINGS = Settings()


def chunks(events):
    return list(
        iter_chat_chunks(events, model="gpt-5.2", completion_id="cc_1", created=0)
    )


# --- request translation ------------------------------------------------- #


def test_chat_to_responses_basic_mapping():
    body = {
        "model": "gpt-5.2",
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "reasoning_effort": "high",
        "max_tokens": 50,
    }
    out = chat_to_responses(body, SETTINGS)
    assert out["instructions"] == "be terse"
    assert out["stream"] is True
    assert out["store"] is False
    assert out["input"] == [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    ]
    assert out["tools"][0]["name"] == "get_weather"
    assert "function" not in out["tools"][0]
    assert out["reasoning"] == {"effort": "high"}
    assert out["max_output_tokens"] == 50
    assert "max_tokens" not in out


def test_chat_to_responses_tool_roundtrip():
    body = {
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"x":1}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "42"},
        ]
    }
    out = chat_to_responses(body, SETTINGS)
    assert out["input"] == [
        {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": '{"x":1}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "42"},
    ]


def test_normalize_responses_body():
    out = normalize_responses_body(
        {"model": "gpt-5.2", "max_output_tokens": 10, "stream": False}, SETTINGS
    )
    assert out["stream"] is True
    assert out["store"] is False
    assert out["max_output_tokens"] == 10


# --- streaming translation ----------------------------------------------- #


def test_stream_text_to_chunks():
    events = [
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Hello"}),
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": " world"}),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
                },
            },
        ),
    ]
    result = chunks(events)
    assert result[0]["choices"][0]["delta"] == {"role": "assistant"}
    contents = [
        c["choices"][0]["delta"].get("content")
        for c in result
        if c["choices"] and c["choices"][0]["delta"].get("content")
    ]
    assert contents == ["Hello", " world"]
    finish = [c for c in result if c["choices"] and c["choices"][0]["finish_reason"]]
    assert finish[0]["choices"][0]["finish_reason"] == "stop"
    usage_chunk = [c for c in result if not c["choices"]][0]
    assert usage_chunk["usage"]["prompt_tokens"] == 3
    assert usage_chunk["usage"]["completion_tokens"] == 2


def test_stream_tool_call_aggregates():
    events = [
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "id": "fc", "call_id": "call_1", "name": "get_weather"},
            },
        ),
        (
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"city":'},
        ),
        (
            "response.function_call_arguments.delta",
            {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '"sf"}'},
        ),
        (
            "response.completed",
            {"type": "response.completed", "response": {"status": "completed", "usage": {}}},
        ),
    ]
    message, finish_reason, _ = aggregate_chat_message(chunks(events))
    assert finish_reason == "tool_calls"
    assert message["content"] is None
    assert message["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"sf"}'},
        }
    ]


def test_tool_call_without_arg_deltas_uses_done_event():
    events = [
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"type": "function_call", "call_id": "c2", "name": "f"},
            },
        ),
        (
            "response.function_call_arguments.done",
            {"type": "response.function_call_arguments.done", "output_index": 0, "arguments": '{"a":1}'},
        ),
        ("response.completed", {"type": "response.completed", "response": {"status": "completed"}}),
    ]
    message, finish_reason, _ = aggregate_chat_message(chunks(events))
    assert finish_reason == "tool_calls"
    assert message["tool_calls"][0]["function"]["arguments"] == '{"a":1}'


def test_incomplete_maps_to_length():
    events = [
        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "x"}),
        (
            "response.incomplete",
            {
                "type": "response.incomplete",
                "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
            },
        ),
    ]
    _, finish_reason, _ = aggregate_chat_message(chunks(events))
    assert finish_reason == "length"


def test_error_event_raises():
    events = [("error", {"type": "response.failed", "response": {"error": {"message": "boom"}}})]
    with pytest.raises(UpstreamStreamError, match="boom"):
        chunks(events)


# --- SSE parsing + final response ---------------------------------------- #


def test_sse_parse_and_collect_final_response():
    sse_text = (
        "event: response.created\n"
        'data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}\n'
        "\n"
        "event: response.completed\n"
        'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[]}}\n'
        "\n"
    )
    events = list(parse_sse_events(iter_sse(sse_text.split("\n"))))
    assert events[0][0] == "response.created"
    final = collect_final_response(events)
    assert final["id"] == "resp_1"
    assert final["status"] == "completed"


def test_collect_final_response_raises_on_late_failure():
    events = [
        ("response.created", {"type": "response.created", "response": {"id": "resp_1"}}),
        ("response.failed", {"type": "response.failed", "response": {"error": {"message": "boom"}}}),
    ]
    with pytest.raises(UpstreamStreamError, match="boom"):
        collect_final_response(events)
