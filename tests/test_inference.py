from unittest.mock import Mock

import pytest

from minillm.inference import InferenceEngine
from minillm.runner import Runner
from minillm.tokenizer import encode


def test_guide_and_api_share_chat_formatting():
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = "formatted"
    tokenizer.encode.return_value = [1, 2]
    messages = [{"role": "user", "content": "Hi"}]
    assert encode(tokenizer, "Hi") == encode(tokenizer, messages)
    tokenizer.apply_chat_template.assert_called_with(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tokenizer.encode.assert_called_with("formatted", add_special_tokens=False)


@pytest.mark.parametrize("last, reason", [(9, "stop"), (8, "length")])
def test_end_token_at_limit_and_usage(monkeypatch, last, reason):
    tok = Mock()
    tok.encode.return_value = [1, 2, 3]
    tok.decode.return_value = "The"
    runner = Mock(eos_ids={9})
    runner.generate.return_value = [7, last]
    monkeypatch.setattr("minillm.inference.tokenizer", lambda path: tok)
    monkeypatch.setattr(Runner, "from_pretrained", Mock(return_value=runner))
    engine = InferenceEngine("test", capacity=5)
    messages = [{"role": "system", "content": "Brief"}, {"role": "user", "content": "Hi"}]
    result = engine.generate(messages, 2)
    assert tok.apply_chat_template.call_args.args[0] == messages
    runner.generate.assert_called_once_with([1, 2, 3], 2)
    tok.decode.assert_called_once_with([7, last], skip_special_tokens=True)
    assert (result.text, result.prompt_tokens, result.completion_tokens) == ("The", 3, 2)
    assert result.finish_reason == reason
