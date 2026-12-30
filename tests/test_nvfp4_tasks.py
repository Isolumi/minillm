from benchmarks.nvfp4.comparison import tasks


def test_keep_first_eligible_question_per_context():
    rows = [
        {"context": "A", "question": "First"},
        {"context": "B", "question": "Second"},
        {"context": "A", "question": "Third"},
        {"context": "A", "question": "Fourth"},
    ]
    seen = []

    def encode(text):
        seen.append(text.rsplit("\n", 1)[-1])
        return [0] * 641 if text.endswith("First") else [3, 4]

    inputs = tasks.select(rows, "squad", encode)
    assert inputs == [{"index": 1, "prompt": [3, 4]}, {"index": 2, "prompt": [3, 4]}]
    assert seen == ["First", "Second", "Third"]


def test_qa_uses_normalized_em_and_multiset_f1():
    assert tasks.answer("The Raptors.", ["a team", "raptors"]) == (1, 1)
    assert tasks.answer("Raptors Raptors", ["the Raptors"]) == (0, 2 / 3)
    assert tasks.answer("", ["Toronto"]) == (0, 0)


def test_code_export_contains_no_solution_or_test():
    sent = []

    def encode(text):
        sent.append(text)
        return [10]

    rows = [{"prompt": "def answer():", "canonical_solution": "secret", "test": "label"}]
    assert tasks.select(rows, "humaneval", encode) == [{"index": 0, "prompt": [10]}]
    assert len(sent) == 1 and "def answer():" in sent[0]
    assert "label" not in sent[0] and "secret" not in sent[0]


def test_only_grade_first_block_without_repairing_python():
    assert tasks.source("def answer():") == "def answer():"
    assert tasks.source("x\n```python\ninvalid\n```\n```py\npass\n```") == "invalid\n"
    assert tasks.source("```Python\r\npass") == "pass"
