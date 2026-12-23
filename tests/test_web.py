"""The web page in docs/play.html has its own copy of the rules. It must match the game's."""

from pathlib import Path

from rl.export_web import rules_js


def test_web_rules_match_the_game():
    saved = Path(__file__).resolve().parents[1] / "docs" / "play" / "rules.js"
    assert saved.read_text(encoding="utf-8") == rules_js(), "run python -m rl.export_web"
