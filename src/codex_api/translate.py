"""Translation between the OpenAI Chat Completions API and the Codex Responses API.

This is the part the project replaces the Vercel AI SDK with. It is deliberately
a focused subset: text, function/tool calls, images-by-URL, usage, and finish
reasons. Reasoning summaries are not surfaced on chat completions (there is no
standard field); use /v1/responses if you want the raw reasoning items.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator

from .config import DEFAULT_MODEL, Settings


class UpstreamStreamError(Exception):
    """Raised when the upstream SSE stream reports an error."""


# --------------------------------------------------------------------------- #
# Request: Chat Completions -> Responses
# --------------------------------------------------------------------------- #


def _text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ]
        return "".join(parts)
    return ""


def _user_content_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "input_text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "input_text", "text": ""}]

    parts: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text" and isinstance(item.get("text"), str):
            parts.append({"type": "input_text", "text": item["text"]})
        elif kind == "image_url":
            image_url = item.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else None
            if isinstance(url, str) and url:
                parts.append({"type": "input_image", "image_url": url})
    return parts or [{"type": "input_text", "text": ""}]


def _tool_output_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    text = _text_from_content(content)
    if text:
        return text
    return json.dumps(content)


def _convert_tools(tools: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        fn = tool.get("function") or {}
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        entry: dict[str, Any] = {
            "type": "function",
            "name": name,
            "parameters": fn.get("parameters")
            or {"type": "object", "properties": {}},
        }
        if isinstance(fn.get("description"), str):
            entry["description"] = fn["description"]
        out.append(entry)
    return out


def _convert_tool_choice(tool_choice: Any) -> Any:
    if tool_choice in (None, "auto", "none", "required"):
        return tool_choice
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = (tool_choice.get("function") or {}).get("name")
        if isinstance(name, str) and name:
            return {"type": "function", "name": name}
    return "auto"


def chat_to_responses(chat: dict[str, Any], settings: Settings) -> dict[str, Any]:
    messages = chat.get("messages") or []
    instructions_parts: list[str] = []
    input_items: list[dict[str, Any]] = []

    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")

        if role in ("system", "developer"):
            text = _text_from_content(content)
            if text:
                instructions_parts.append(text)
        elif role == "user":
            input_items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": _user_content_parts(content),
                }
            )
        elif role == "assistant":
            text = _text_from_content(content)
            if text:
                input_items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                    }
                )
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                fn = tool_call.get("function") or {}
                call_id = tool_call.get("id")
                name = fn.get("name")
                if not call_id or not name:
                    continue
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if not call_id:
                continue
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _tool_output_text(content),
                }
            )

    instructions = (
        "\n\n".join(instructions_parts)
        if instructions_parts
        else settings.instructions
    )

    body: dict[str, Any] = {
        "model": chat.get("model") or DEFAULT_MODEL,
        "instructions": instructions,
        "input": input_items,
        "stream": True,
        "store": False,
    }

    tools = _convert_tools(chat.get("tools"))
    if tools:
        body["tools"] = tools
    tool_choice = _convert_tool_choice(chat.get("tool_choice"))
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if chat.get("temperature") is not None:
        body["temperature"] = chat["temperature"]
    if chat.get("top_p") is not None:
        body["top_p"] = chat["top_p"]
    max_output_tokens = chat.get("max_completion_tokens", chat.get("max_tokens"))
    if max_output_tokens is not None:
        body["max_output_tokens"] = max_output_tokens
    if chat.get("parallel_tool_calls") is not None:
        body["parallel_tool_calls"] = chat["parallel_tool_calls"]
    effort = chat.get("reasoning_effort")
    if isinstance(effort, str) and effort:
        body["reasoning"] = {"effort": effort}

    return body


def normalize_responses_body(
    body: dict[str, Any], settings: Settings
) -> dict[str, Any]:
    """Prepare a native /v1/responses body for the Codex backend."""
    normalized = dict(body)
    if not isinstance(normalized.get("instructions"), str):
        normalized["instructions"] = settings.instructions
    if "store" not in normalized:
        normalized["store"] = False
    # Codex only supports streaming; we aggregate downstream when the client
    # asked for a non-streaming response.
    normalized["stream"] = True
    return normalized


# --------------------------------------------------------------------------- #
# Response: Responses SSE -> Chat Completions
# --------------------------------------------------------------------------- #


def _map_usage(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    mapped: dict[str, Any] = {
        "prompt_tokens": usage.get("input_tokens") or 0,
        "completion_tokens": usage.get("output_tokens") or 0,
        "total_tokens": usage.get("total_tokens") or 0,
    }
    input_details = usage.get("input_tokens_details")
    if isinstance(input_details, dict) and input_details.get("cached_tokens") is not None:
        mapped["prompt_tokens_details"] = {
            "cached_tokens": input_details["cached_tokens"]
        }
    output_details = usage.get("output_tokens_details")
    if isinstance(output_details, dict) and output_details.get("reasoning_tokens") is not None:
        mapped["completion_tokens_details"] = {
            "reasoning_tokens": output_details["reasoning_tokens"]
        }
    return mapped


def _finish_reason(response: dict[str, Any], tool_count: int) -> str:
    if response.get("status") == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason")
        if reason == "max_output_tokens":
            return "length"
    if tool_count > 0:
        return "tool_calls"
    return "stop"


def _error_message(data: Any) -> str:
    if isinstance(data, dict):
        response = data.get("response")
        if isinstance(response, dict) and isinstance(response.get("error"), dict):
            message = response["error"].get("message")
            if isinstance(message, str):
                return message
        if isinstance(data.get("error"), dict):
            message = data["error"].get("message")
            if isinstance(message, str):
                return message
        if isinstance(data.get("message"), str):
            return data["message"]
    return "Upstream stream failed."


def _chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def iter_chat_chunks(
    events: Iterable[tuple[str | None, dict[str, Any]]],
    *,
    model: str,
    completion_id: str,
    created: int,
) -> Iterator[dict[str, Any]]:
    """Translate parsed Responses SSE events into chat.completion.chunk dicts."""
    yield _chunk(completion_id, created, model, {"role": "assistant"}, None)

    tool_index_by_output: dict[Any, int] = {}
    args_emitted: set[Any] = set()
    tool_count = 0
    finish_reason = "stop"
    usage: dict[str, Any] | None = None

    for event_name, data in events:
        kind = data.get("type") or event_name

        if kind == "response.output_item.added":
            item = data.get("item") or {}
            if item.get("type") == "function_call":
                output_index = data.get("output_index")
                index = tool_count
                tool_count += 1
                tool_index_by_output[output_index] = index
                yield _chunk(
                    completion_id,
                    created,
                    model,
                    {
                        "tool_calls": [
                            {
                                "index": index,
                                "id": item.get("call_id") or item.get("id"),
                                "type": "function",
                                "function": {
                                    "name": item.get("name"),
                                    "arguments": "",
                                },
                            }
                        ]
                    },
                    None,
                )

        elif kind == "response.output_text.delta":
            delta = data.get("delta")
            if isinstance(delta, str) and delta:
                yield _chunk(completion_id, created, model, {"content": delta}, None)

        elif kind == "response.function_call_arguments.delta":
            output_index = data.get("output_index")
            index = tool_index_by_output.get(output_index)
            delta = data.get("delta")
            if index is not None and isinstance(delta, str):
                args_emitted.add(output_index)
                yield _chunk(
                    completion_id,
                    created,
                    model,
                    {"tool_calls": [{"index": index, "function": {"arguments": delta}}]},
                    None,
                )

        elif kind == "response.function_call_arguments.done":
            output_index = data.get("output_index")
            index = tool_index_by_output.get(output_index)
            if index is not None and output_index not in args_emitted:
                arguments = data.get("arguments")
                if isinstance(arguments, str) and arguments:
                    args_emitted.add(output_index)
                    yield _chunk(
                        completion_id,
                        created,
                        model,
                        {
                            "tool_calls": [
                                {"index": index, "function": {"arguments": arguments}}
                            ]
                        },
                        None,
                    )

        elif kind == "response.output_item.done":
            item = data.get("item") or {}
            if item.get("type") == "function_call":
                output_index = data.get("output_index")
                index = tool_index_by_output.get(output_index)
                if index is not None and output_index not in args_emitted:
                    arguments = item.get("arguments")
                    if isinstance(arguments, str) and arguments:
                        args_emitted.add(output_index)
                        yield _chunk(
                            completion_id,
                            created,
                            model,
                            {
                                "tool_calls": [
                                    {
                                        "index": index,
                                        "function": {"arguments": arguments},
                                    }
                                ]
                            },
                            None,
                        )

        elif kind in ("response.completed", "response.incomplete"):
            response = data.get("response") or {}
            usage = _map_usage(response.get("usage"))
            finish_reason = _finish_reason(response, tool_count)

        elif kind == "response.failed" or event_name == "error":
            raise UpstreamStreamError(_error_message(data))

    yield _chunk(completion_id, created, model, {}, finish_reason)
    if usage is not None:
        yield {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage,
        }


def aggregate_chat_message(
    chunks: Iterable[dict[str, Any]],
) -> tuple[dict[str, Any], str, dict[str, Any] | None]:
    """Fold streaming chunks into a single chat message + finish reason + usage."""
    content_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    usage: dict[str, Any] | None = None

    for chunk in chunks:
        if not chunk.get("choices"):
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            continue
        choice = chunk["choices"][0]
        delta = choice.get("delta") or {}
        if isinstance(delta.get("content"), str):
            content_parts.append(delta["content"])
        for entry in delta.get("tool_calls") or []:
            index = entry.get("index", 0)
            slot = tool_calls.setdefault(
                index, {"id": None, "name": None, "arguments": ""}
            )
            if entry.get("id"):
                slot["id"] = entry["id"]
            fn = entry.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            if isinstance(fn.get("arguments"), str):
                slot["arguments"] += fn["arguments"]
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]

    message: dict[str, Any] = {"role": "assistant"}
    text = "".join(content_parts)
    message["content"] = text if text else None
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": tool_calls[index]["id"],
                "type": "function",
                "function": {
                    "name": tool_calls[index]["name"],
                    "arguments": tool_calls[index]["arguments"],
                },
            }
            for index in sorted(tool_calls)
        ]

    return message, finish_reason, usage


def collect_final_response(
    events: Iterable[tuple[str | None, dict[str, Any]]],
) -> dict[str, Any]:
    """Return the final native Responses object from an SSE stream."""
    latest: dict[str, Any] | None = None
    for event_name, data in events:
        if event_name == "error" or data.get("type") == "response.failed":
            raise UpstreamStreamError(_error_message(data))
        response = data.get("response")
        if isinstance(response, dict):
            latest = response

    if latest is not None:
        return latest
    raise UpstreamStreamError("No completed response found in stream.")
