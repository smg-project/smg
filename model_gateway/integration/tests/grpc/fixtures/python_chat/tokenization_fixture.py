from transformers import PreTrainedTokenizerFast

from .rendering_fixture import render


class FixtureTokenizer(PreTrainedTokenizerFast):
    def apply_chat_template(
        self,
        conversation,
        tools=None,
        tokenize=True,
        add_generation_prompt=False,
        marker=None,
        continue_final_message=False,
        **kwargs,
    ):
        assert not tokenize
        if marker == "closed-thinking":
            assert kwargs == {"enable_thinking": False}
            header = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            return conversation[-1]["content"] + (header if add_generation_prompt else "")
        assert not kwargs, kwargs
        assistant_prefix = "checkpoint "
        if marker == "reasoning":
            assistant_prefix += "<|im_start|>assistant\n"
        if continue_final_message:
            assert not add_generation_prompt
            assert conversation[-1]["role"] == "assistant"
            return assistant_prefix + conversation[-1]["content"]
        if marker == "reasoning":
            return assistant_prefix + "<think>\n"
        if marker == "fail":
            raise ValueError("fixture renderer refused")
        if marker == "non-string":
            return [42]
        self.render_count = getattr(self, "render_count", 0) + 1
        return render(conversation, tools, add_generation_prompt, marker, self.render_count)
