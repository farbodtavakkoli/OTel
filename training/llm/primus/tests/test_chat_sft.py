import json

import pytest

from otel_recipes import chat_sft


class StubTokenizer:
    """ChatML-like template that opens assistant turns with an empty think block."""

    eos_token = "<eos>"
    name_or_path = "stub"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if not messages:
            raise ValueError("empty conversation")
        text = ""
        for message in messages:
            think = "<think></think>" if message["role"] == "assistant" else ""
            text += f"<{message['role']}>{think}{message['content']}<eos>\n"
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def row(*turns):
    roles = ["user", "assistant"]
    return [{"role": roles[i % 2], "content": content} for i, content in enumerate(turns)]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps({"messages": messages}) + "\n" for messages in rows), encoding="utf-8")


def test_prompt_plus_answer_plus_eos_is_the_template_rendering():
    tokenizer = StubTokenizer()
    messages = row("question one", "answer one", "question two", "answer two")
    prompt, answer = chat_sft.render_chat_row(messages, tokenizer)

    assert prompt.endswith("<user>question two<eos>\n<assistant>")
    assert answer == "<think></think>answer two"
    assert prompt + answer + tokenizer.eos_token == tokenizer.apply_chat_template(messages).rstrip()


@pytest.mark.parametrize("messages", [
    [],
    "not a list",
    row("only a question"),
    [{"role": "assistant", "content": "alone"}],
    [{"role": "user", "content": "q"}, "not a dict"],
    [{"role": "user", "content": "q"}, None],
])
def test_rows_without_a_prompt_and_final_assistant_turn_are_rejected(messages):
    with pytest.raises(ValueError, match="final assistant turn"):
        chat_sft.render_chat_row(messages, StubTokenizer())


def test_template_that_does_not_end_with_eos_is_rejected():
    tokenizer = StubTokenizer()
    tokenizer.eos_token = "<other>"
    with pytest.raises(ValueError, match="cannot split"):
        chat_sft.render_chat_row(row("q", "a"), tokenizer)


def test_render_split_drops_long_rows_and_reuses_its_output(tmp_path):
    source = tmp_path / "training.jsonl"
    write_jsonl(source, [row("short", "fine"), row("long", "a b c d e f g h i j")])
    target = tmp_path / "rendered" / "training.jsonl"

    assert chat_sft.render_split(str(source), str(target), StubTokenizer(), seq_length=6) == 1
    rendered = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert rendered == [{"input": "<user>short<eos>\n<assistant>", "output": "<think></think>fine"}]

    target.write_text("sentinel\n", encoding="utf-8")
    assert chat_sft.render_split(str(source), str(target), StubTokenizer(), seq_length=6) == 1
    assert target.read_text(encoding="utf-8") == "sentinel\n", "unchanged input must not be rendered again"

    assert chat_sft.render_split(str(source), str(target), StubTokenizer(), seq_length=64) == 2


def test_render_split_names_the_bad_row_and_leaves_no_partial_file(tmp_path):
    source = tmp_path / "training.jsonl"
    write_jsonl(source, [row("q", "a"), row("no answer")])
    target = tmp_path / "rendered" / "training.jsonl"

    with pytest.raises(ValueError, match="line 2"):
        chat_sft.render_split(str(source), str(target), StubTokenizer(), seq_length=64)
    assert sorted(p.name for p in target.parent.iterdir()) == ["training.jsonl.lock"]
