"""Render text with the AutoTokenizer of the checkpoint named at startup."""

import inspect
import json
import os
import shutil
import sys
from pathlib import Path


def local_checkpoint(checkpoint, staging):
    # For a local load, Transformers resolves the .py path before hashing
    # relative imports. In an HF snapshot that yields blobs/<hash>, beside
    # which the imported .py filenames do not exist. Keep the checkpoint's
    # layout, copying the code and linking data such as the vocabulary.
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
    """The tokenizer uses the Transformers base chat templating method."""


def load_renderer(checkpoint):
    # AutoClass can follow a repo_id--module.Class reference even from a
    # local snapshot. The tokenizer and its code must come from this directory.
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


def render_chat(render, parameters, has_kwargs, request):
    kwargs = request["kwargs"] or {}
    for name in ("conversation", "messages", "chat_template", "tools", "continue_final_message"):
        kwargs.pop(name, None)
    kwargs["tokenize"] = False
    kwargs.pop("add_generation_prompt", None)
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
    return render(request["messages"], **kwargs)


def main():
    # Keep checkpoint prints and native-library stdout out of the reply pipe.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def reply(status, **fields):
        print(json.dumps({"status": status, **fields}), file=output, flush=True)

    try:
        checkpoint = local_checkpoint(Path(sys.argv[1]), Path(sys.argv[2]))
        render, parameters, has_kwargs = load_renderer(checkpoint)
    except NoCustomRenderer as error:
        reply("unsupported", message=str(error))
        return
    except Exception as error:
        reply("error", message=f"{type(error).__name__}: {error}")
        return
    reply("ready", parameters=sorted(parameters))

    for line in sys.stdin.buffer:
        try:
            prompt = render_chat(render, parameters, has_kwargs, json.loads(line))
        except Exception as error:
            reply("error", message=f"{type(error).__name__}: {error}")
            continue
        if isinstance(prompt, str):
            reply("rendered", prompt=prompt)
        else:
            reply(
                "invalid_output",
                message=f"Python apply_chat_template(tokenize=False) must return str, got {type(prompt).__name__}",
            )


if __name__ == "__main__":
    main()
