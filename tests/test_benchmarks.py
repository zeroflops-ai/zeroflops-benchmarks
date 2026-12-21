import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT))

from scoring import GEN_TOKENS, score  # noqa: E402
from strong_prompts import SYSTEM, pick_examples, strong_messages  # noqa: E402
from suites import dataset_hash, load_suite  # noqa: E402


def test_suites_are_deterministic():
    a, b = load_suite("erp_json"), load_suite("erp_json")
    assert dataset_hash(a[0]) == dataset_hash(b[0]) and len(a[0]) == 400 and len(a[1]) == 100


def test_gold_targets_score_perfectly():
    for suite in ("erp_json", "client_sql", "ticket_route", "brand_voice"):
        _, test = load_suite(suite)
        items = test[:15]
        assert score(suite, items, [it["target"] for it in items])["primary"] > 0.99, suite


def test_garbage_scores_zero():
    for suite in ("erp_json", "client_sql", "ticket_route"):
        _, test = load_suite(suite)
        assert score(suite, test[:10], ["I cannot help with that."] * 10)["primary"] == 0.0, suite


def test_strong_prompt_messages():
    for suite in SYSTEM:
        train, test = load_suite(suite)
        shots = pick_examples(suite, train)
        m = strong_messages(suite, shots, test[0]["prompt"])
        assert m[0]["role"] == "system" and len(m) == 1 + 2 * len(shots) + 1 and m[-1]["role"] == "user"
        assert suite in GEN_TOKENS


def test_verify_live_imports():
    import verify_live
    assert set(verify_live.CATALOG) == set(verify_live.PUBLISHED)
