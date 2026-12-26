"""The results page says what the ledger says."""

import runpy
from pathlib import Path

PROOF = Path(__file__).parents[2] / "proof"


def test_the_results_page_is_current():
    page = runpy.run_path(str(PROOF / "score/page.py"))["page"]()
    assert (PROOF / "RESULTS.md").read_text(encoding="utf-8") == page, "run: uv run python proof/score/page.py"
