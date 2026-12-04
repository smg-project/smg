"""Render chat text with the tokenizer of the checkpoint named at the start; frames by length."""

import inspect
import json
import os
import shutil
import struct
import sys
from pathlib import Path

MAX_FRAME_BYTES = 64 << 20
# The names the gateway sets itself; a client keyword of the same name is never passed.
OWN_NAMES = {
    "conversation",
    "messages",
    "chat_template",
    "tokenize",
    "add_generation_prompt",
    "tools",
    "documents",
    "continue_final_message",
}


def local_checkpoint(checkpoint, workdir):
    # A hub snapshot links its files into blobs/<hash>; Transformers resolves a module's path before
    # it hashes relative imports, so copy the code beside the links and keep the layout.
    directories = set()
    for module in checkpoint.rglob("*.py"):
        if module.is_symlink():
            directory = module.parent
            while directory not in directories:
                directories.add(directory)
                if directory == checkpoint:
                    break
                directory = directory.parent
    if not directories:
        return checkpoint
    staging = workdir / "checkpoint"
    for directory in directories:
        target = staging / directory.relative_to(checkpoint)
        target.mkdir(parents=True, exist_ok=True)
        for entry in directory.iterdir():
            if entry in directories:
                continue
            copy = target / entry.name
            if entry.suffix == ".py" and entry.is_file():
                shutil.copyfile(entry, copy)
            else:
                copy.symlink_to(entry, target_is_directory=entry.is_dir())
    return staging


class NoCustomRenderer(Exception):
    """The tokenizer keeps the base chat templating method."""


def load_renderer(checkpoint):
    # The code must come from this directory, never from another repository.
    for filename in ("tokenizer_config.json", "config.json"):
        path = checkpoint / filename
        if path.is_file():
            auto_map = json.loads(path.read_bytes()).get("auto_map", {})
            config = auto_map if isinstance(auto_map, dict) else {"AutoTokenizer": auto_map}
            for name in ("AutoConfig", "AutoTokenizer"):
                refs = config.get(name)
                refs = refs if isinstance(refs, list) else [refs]
                if any(isinstance(ref, str) and "--" in ref for ref in refs):
                    raise ValueError(f"{filename} refers to {name} code in another repository")

    from transformers import AutoTokenizer
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, trust_remote_code=True, local_files_only=True
    )
    render = getattr(tokenizer, "apply_chat_template", None)
    base = PreTrainedTokenizerBase.apply_chat_template
    implementation = inspect.unwrap(getattr(render, "__func__", render))
    if not callable(render) or implementation is inspect.unwrap(base):
        raise NoCustomRenderer(
            f"{type(tokenizer).__name__} has no custom apply_chat_template override"
        )
    signature = inspect.signature(render)
    parameters = {
        name
        for name, param in signature.parameters.items()
        if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    }
    has_kwargs = any(param.kind == param.VAR_KEYWORD for param in signature.parameters.values())
    return render, parameters, has_kwargs


class InvalidOutput(Exception):
    """The method answered something that is not prompt text."""


def render_chat(render, parameters, has_kwargs, request):
    # A client keyword passes where the method declares it or takes **kwargs, never in place of
    # a name the gateway sets itself.
    kwargs = {
        name: value
        for name, value in (request["kwargs"] or {}).items()
        if (has_kwargs or name in parameters) and name not in OWN_NAMES
    }
    if has_kwargs or "add_generation_prompt" in parameters:
        kwargs["add_generation_prompt"] = request["add_generation_prompt"]
    for name in ("tools", "documents"):
        if request[name] is not None or name in parameters:
            kwargs[name] = request[name]
    if "continue_final_message" in parameters:
        kwargs["continue_final_message"] = request["continue_final_message"]
    if request["thinking"] is not None and not {"thinking", "enable_thinking"}.intersection(kwargs):
        for name in ("thinking", "enable_thinking"):
            if name in parameters:
                kwargs[name] = request["thinking"]
                break
    prompt = render(request["messages"], tokenize=False, **kwargs)
    if not isinstance(prompt, str):
        raise InvalidOutput(
            f"Python apply_chat_template(tokenize=False) must return str, got {type(prompt).__name__}"
        )
    return prompt


def read_frame(stream):
    header = stream.read(4)
    if len(header) < 4:
        return None
    (length,) = struct.unpack(">I", header)
    if length > MAX_FRAME_BYTES:
        raise ValueError("frame over the bound")
    payload = stream.read(length)
    if len(payload) < length:
        return None
    return json.loads(payload)


def main():
    # Prints of the checkpoint and of native libraries go to the error stream, not the reply pipe.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def reply(status, **fields):
        payload = json.dumps({"status": status, **fields}).encode()
        if len(payload) > MAX_FRAME_BYTES:
            # An answer over the bound is refused here; the process serves on.
            message = "the answer passes the size bound of the chat renderer"
            payload = json.dumps({"status": "error", "message": message}).encode()
        replies.write(struct.pack(">I", len(payload)) + payload)
        replies.flush()

    try:
        checkpoint = local_checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))
        render, parameters, has_kwargs = load_renderer(checkpoint)
    except NoCustomRenderer as error:
        reply("unsupported", message=str(error))
        return
    except Exception as error:
        reply("error", message=f"{type(error).__name__}: {error}")
        return
    reply("ready", parameters=sorted(parameters), any_keyword=has_kwargs)

    requests = sys.stdin.buffer
    while (request := read_frame(requests)) is not None:
        try:
            prompt = render_chat(render, parameters, has_kwargs, request)
        except InvalidOutput as error:
            reply("invalid_output", message=str(error))
            continue
        except Exception as error:
            reply("error", message=f"{type(error).__name__}: {error}")
            continue
        reply("rendered", prompt=prompt)


if __name__ == "__main__":
    main()
