from collections import defaultdict

from src.prepare_data import split_groups


def test_group_split_has_no_leakage_and_is_reproducible():
    rows = []
    for group in range(100):
        for label in (0, 1):
            rows.append(
                {
                    "group_id": f"group-{group}",
                    "label": str(label),
                    "statement": f"{group}-{label}",
                }
            )
    ratios = {"train": 0.60, "validation": 0.20, "test": 0.20}
    first = split_groups(rows, ratios, seed=42)
    second = split_groups(rows, ratios, seed=42)
    assert first == second
    assert len(first) == 100
    counts = defaultdict(int)
    for split in first.values():
        counts[split] += 1
    assert counts == {"train": 60, "validation": 20, "test": 20}
    for row in rows:
        assert first[row["group_id"]] in {"train", "validation", "test"}

