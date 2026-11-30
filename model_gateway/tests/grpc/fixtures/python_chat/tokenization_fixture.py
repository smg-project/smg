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
        **kwargs,
    ):
        assert not tokenize
        assert not kwargs, kwargs
        if marker == "fail":
            raise ValueError("fixture renderer refused")
        if marker == "non-string":
            return [42]
        self.render_count = getattr(self, "render_count", 0) + 1
        return render(conversation, tools, add_generation_prompt, marker, self.render_count)
