"""Exercise the worker's argument mapping with standard-library callables."""

import runpy
import sys

render_chat = runpy.run_path(sys.argv[1])["render_chat"]
messages = [{"role": "assistant", "content": "unfinished"}]
tools = [{"name": "weather"}]
request = {
    "messages": messages,
    "tools": tools,
    "documents": None,
    "add_generation_prompt": False,
    "continue_final_message": True,
    "thinking": True,
    "kwargs": {
        "conversation": "invalid",
        "messages": "invalid",
        "chat_template": "invalid",
        "tools": "invalid",
        "tokenize": True,
        "add_generation_prompt": True,
        "continue_final_message": False,
        "enable_thinking": False,
        "marker": "explicit",
    },
}


def capture(conversation, **kwargs):
    assert conversation == messages
    return kwargs


declared = {"continue_final_message", "enable_thinking", "documents"}
assert render_chat(capture, declared, True, request) == {
    "tools": tools,
    "documents": None,
    "tokenize": False,
    "add_generation_prompt": False,
    "continue_final_message": True,
    "enable_thinking": False,
    "marker": "explicit",
}

request["kwargs"] = None
request["tools"] = None
assert render_chat(capture, set(), True, request) == {
    "tokenize": False,
    "add_generation_prompt": False,
}


def strict(conversation, *, tokenize, thinking, continue_final_message):
    assert conversation == messages
    assert not tokenize
    assert thinking
    assert continue_final_message
    return "continued"


assert (
    render_chat(strict, {"tokenize", "thinking", "continue_final_message"}, False, request)
    == "continued"
)
