from pathlib import Path

PROOF = Path(__file__).parents[2] / "proof"


def test_proof_scripts_do_not_name_themselves_to_services():
    """Requests go through agentmap.core.http, which is generic, or carry a library's own default."""
    for path in PROOF.rglob("*.py"):
        assert "user-agent" not in path.read_text(encoding="utf-8").lower(), path
