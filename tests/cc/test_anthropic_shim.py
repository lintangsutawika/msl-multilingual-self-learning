import json

import anthropic_shim as shim


def claude_code_request():
    """What Claude Code sends (trimmed): system blocks with cache_control, a tool round trip, thinking, tools."""
    return {
        "model": "qwen3.6-35B-A3B", "max_tokens": 16384, "stream": True, "temperature": 1,
        "thinking": {"type": "enabled", "budget_tokens": 31999}, "metadata": {"user_id": "x"},
        "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
                   {"type": "text", "text": "Env: linux"}],
        "tools": [{"name": "Bash", "description": "Run a command", "input_schema": {"type": "object", "properties": {
                      "command": {"type": "string"}}, "required": ["command"]}},
                  {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Train a model."}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I should look at the data.", "signature": ""},
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls /workspace"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "public"}]},
                {"type": "text", "text": "<system-reminder>todo</system-reminder>"}]},
        ],
    }


def test_request_translation():
    req = shim.anthropic_to_openai(claude_code_request())
    assert req["stream"] is False and req["max_tokens"] == 16384 and req["model"] == "qwen3.6-35B-A3B"
    # sampling / thinking / metadata are NOT passed: the pool's request_defaults decide
    for k in ("temperature", "top_p", "top_k", "thinking", "metadata", "reasoning_effort"):
        assert k not in req
    m = req["messages"]
    assert m[0] == {"role": "system", "content": "You are Claude Code.\n\nEnv: linux"}
    assert m[1] == {"role": "user", "content": "Train a model."}
    assert m[2]["role"] == "assistant" and m[2]["content"] == "Looking."
    assert m[2]["reasoning_content"] == "I should look at the data."
    assert m[2]["tool_calls"][0]["id"] == "toolu_1"
    assert json.loads(m[2]["tool_calls"][0]["function"]["arguments"]) == {"command": "ls /workspace"}
    assert m[3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "public"}  # tool result before user text
    assert m[4] == {"role": "user", "content": "<system-reminder>todo</system-reminder>"}
    assert [t["function"]["name"] for t in req["tools"]] == ["Bash"]  # server tool dropped
    assert req["tools"][0]["function"]["parameters"]["required"] == ["command"]


def test_tool_choice_and_errors():
    body = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t", "is_error": True, "content": "boom"}]}],
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}}], "tool_choice": {"type": "any"},
        "stop_sequences": ["X"]}
    req = shim.anthropic_to_openai(body)
    assert req["tool_choice"] == "required" and req["stop"] == ["X"]
    assert req["messages"][0]["content"] == "[tool error] boom"
    body["tool_choice"] = {"type": "tool", "name": "Bash"}
    assert shim.anthropic_to_openai(body)["tool_choice"] == {"type": "function", "function": {"name": "Bash"}}


def test_images():
    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
        {"type": "text", "text": "what is this"}]}]}
    m = shim.anthropic_to_openai(body)["messages"][0]
    assert m["content"][0] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}


def sglang_response(**msg):
    return {"id": "chatcmpl-abc123", "model": "qwen", "choices": [{"index": 0, "finish_reason": msg.pop("finish", "tool_calls"),
            "message": {"role": "assistant", **msg}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 60}}}


def test_response_translation_tool_call_and_reasoning():
    r = sglang_response(content="", reasoning_content="think", tool_calls=[
        {"id": "call_9", "type": "function", "function": {"name": "Bash", "arguments": "{\"command\": \"nvidia-smi\"}"}}])
    msg = shim.openai_to_anthropic(r, model="qwen3.6-35B-A3B")
    assert msg["stop_reason"] == "tool_use" and msg["model"] == "qwen3.6-35B-A3B"
    assert [b["type"] for b in msg["content"]] == ["thinking", "tool_use"]  # empty text dropped
    assert msg["content"][1] == {"type": "tool_use", "id": "call_9", "name": "Bash", "input": {"command": "nvidia-smi"}}
    assert msg["usage"] == {"input_tokens": 40, "output_tokens": 20, "cache_read_input_tokens": 60,
                            "cache_creation_input_tokens": 0}


def test_response_bad_arguments_and_stop_reasons():
    r = sglang_response(content="x", tool_calls=[{"id": "c", "function": {"name": "Bash", "arguments": "{oops"}}])
    assert shim.openai_to_anthropic(r)["content"][1]["input"] == {"_raw_arguments": "{oops"}
    assert shim.openai_to_anthropic(sglang_response(content="done", finish="stop"))["stop_reason"] == "end_turn"
    assert shim.openai_to_anthropic(sglang_response(content="..", finish="length"))["stop_reason"] == "max_tokens"
    empty = shim.openai_to_anthropic(sglang_response(content=None, finish="stop"))
    assert empty["content"] == [{"type": "text", "text": ""}]


def parse_sse(text):
    events = []
    for chunk in text.strip().split("\n\n"):
        ev, data = chunk.split("\n")
        assert ev.startswith("event: ") and data.startswith("data: ")
        d = json.loads(data[6:])
        assert d["type"] == ev[7:]
        events.append(d)
    return events


def test_sse_reassembles_to_the_message():
    r = sglang_response(content="Plan:", reasoning_content="hmm", tool_calls=[
        {"id": "call_1", "function": {"name": "Write", "arguments": "{\"file_path\": \"/a.py\", \"content\": \"print(1)\"}"}}])
    msg = shim.openai_to_anthropic(r)
    ev = parse_sse(shim.anthropic_sse(msg))
    assert ev[0]["type"] == "message_start" and ev[-1]["type"] == "message_stop"
    blocks = {}
    for e in ev:
        if e["type"] == "content_block_start":
            blocks[e["index"]] = dict(e["content_block"])
            if blocks[e["index"]]["type"] == "tool_use":
                blocks[e["index"]]["_json"] = ""
        elif e["type"] == "content_block_delta":
            d, b = e["delta"], blocks[e["index"]]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "input_json_delta":
                b["_json"] += d["partial_json"]
    rebuilt = []
    for i in sorted(blocks):
        b = blocks[i]
        if b["type"] == "tool_use":
            b["input"] = json.loads(b.pop("_json"))
        rebuilt.append(b)
    assert rebuilt == msg["content"]
    md = [e for e in ev if e["type"] == "message_delta"][0]
    assert md["delta"]["stop_reason"] == "tool_use" and md["usage"]["output_tokens"] == 20


def test_count_tokens_and_error():
    assert shim.count_tokens({"messages": [{"role": "user", "content": "x" * 400}]}) > 90
    assert shim.anthropic_error(400, "prompt is too long")["error"]["type"] == "invalid_request_error"


def test_system_messages_in_conversation_become_reminders():
    body = {"model": "m", "system": "S", "messages": [
        {"role": "user", "content": "task"}, {"role": "system", "content": "# Environment\nlinux"},
        {"role": "assistant", "content": "ok"}]}
    m = shim.anthropic_to_openai(body)["messages"]
    assert [x["role"] for x in m] == ["system", "user", "user", "assistant"]
    assert m[0]["content"] == "S" and m[2]["content"] == "<system-reminder>\n# Environment\nlinux\n</system-reminder>"
    assert sum(x["role"] == "system" for x in m) == 1


def test_message_ids_unique():
    r = sglang_response(content="a", finish="stop")
    assert shim.openai_to_anthropic(r)["id"] != shim.openai_to_anthropic(r)["id"]
