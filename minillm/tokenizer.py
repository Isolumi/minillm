"""The guide and the API use the same chat formatting and token IDs."""
from pathlib import Path

DEFAULT_MODEL = Path("models/qwen3-8b")


def tokenizer(model_path=DEFAULT_MODEL):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def format_chat(tok, messages):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def encode(tok, messages):
    return tok.encode(format_chat(tok, messages), add_special_tokens=False)
