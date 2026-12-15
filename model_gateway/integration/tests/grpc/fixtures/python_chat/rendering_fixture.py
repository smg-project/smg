def render(messages, tools, generate, marker, render_count):
    user, assistant, result = messages
    assert assistant["content"] == ""
    arguments = assistant["tool_calls"][0]["function"]["arguments"]
    return " ".join(
        [
            "first" if render_count == 1 else "reused",
            user["content"],
            arguments["city"],
            result["content"],
            tools[0]["function"]["name"],
            marker,
            "generate" if generate else "closed",
        ]
    )
