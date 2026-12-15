"""Run the reusable cells of notebook 10 without a GPU or any model.

Same convention as tests/superposition: code cells whose first line starts with
`# lib:` are executed, in order, into one namespace.
"""

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "notebooks" / "10-two-hop-replication.ipynb"
FACTS = REPO / "eval" / "prompts" / "two-hop-facts-v1.json"


@pytest.fixture(scope="session")
def lib():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    ns = {"__name__": "nb10_lib"}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and src.lstrip().startswith("# lib:"):
            exec(compile(src, f"{NB.name}:{cell.get('id', '')}", "exec"), ns)  # our own notebook
    return ns


@pytest.fixture
def facts():
    return json.loads(FACTS.read_text(encoding="utf-8"))


class StubTokenizer:
    """One number per letter, with the leading space joined to the first letter, as in real tokenizers."""

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        return [hash(p) for p in (text[:2], *text[2:])]


@pytest.fixture
def stub_tok():
    return StubTokenizer()
