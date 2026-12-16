from pathlib import Path

import pytest


@pytest.mark.parametrize("document", ["README.md", "docs/model.md", "docs/backends.md"])
def test_python_snippets(document):
    path = Path(__file__).parents[1] / document
    snippets = path.read_text(encoding="utf-8").split("```python\n")[1:]
    assert snippets
    for snippet in snippets:
        source = snippet.split("```", 1)[0]
        exec(compile(source, document, "exec"), {})
