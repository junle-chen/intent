"""Run final-only SFT with the exact optimizer blocks used by an OPSD4 run."""

from __future__ import annotations

from collections import defaultdict
import runpy
from typing import Any


CONDITIONS = ("clean", "neutral", "discussed", "revision")


def matched_history_blocks(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    epoch: int,
    pairs_per_update: int,
) -> list[list[dict[str, dict[str, Any]]]]:
    """Reconstruct OPSD4's recorded update/rank/source order without reshuffling."""

    del seed
    if epoch != 0:
        raise ValueError("OPSD4-matched SFT is fixed to one recorded epoch")
    groups: dict[str, dict[str, Any]] = {}
    metadata: dict[str, tuple[int, int, int]] = {}
    required = {f"final_{condition}" for condition in CONDITIONS}
    for row in rows:
        task_id = str(row["task_id"])
        state = str(row["state"])
        if state not in required:
            raise ValueError(f"unexpected matched-SFT state: {state}")
        group = groups.setdefault(task_id, {})
        if state in group:
            raise ValueError("duplicate matched-SFT source/condition")
        group[state] = row
        value = (
            int(row["opsd_update"]),
            int(row["opsd_rank"]),
            int(row["opsd_local_index"]),
        )
        previous = metadata.setdefault(task_id, value)
        if previous != value:
            raise ValueError("one matched-SFT source occurrence spans OPSD blocks")
    if not groups or any(set(group) != required for group in groups.values()):
        raise ValueError("each matched-SFT source occurrence needs C/N/D/R")

    by_update: dict[int, list[str]] = defaultdict(list)
    for task_id, (update, _rank, _local_index) in metadata.items():
        by_update[update].append(task_id)
    expected_updates = list(range(1, len(by_update) + 1))
    if sorted(by_update) != expected_updates:
        raise ValueError("OPSD4 updates must be contiguous and one-indexed")

    blocks = []
    for update in expected_updates:
        task_ids = sorted(by_update[update], key=metadata.__getitem__)
        if len(task_ids) != pairs_per_update:
            raise ValueError(
                f"OPSD4 update {update} has {len(task_ids)} sources; "
                f"expected {pairs_per_update}"
            )
        blocks.append([groups[task_id] for task_id in task_ids])
    return blocks


def install_constant_learning_rate() -> None:
    """Make the reused history-SFT trainer match OPSD4's constant AdamW LR."""

    import torch

    original = torch.optim.lr_scheduler.LambdaLR

    def constant_lambda_lr(optimizer, _lr_lambda, *args, **kwargs):
        return original(optimizer, lambda _step: 1.0, *args, **kwargs)

    torch.optim.lr_scheduler.LambdaLR = constant_lambda_lr


def main() -> None:
    from src.opsd import history_sft

    history_sft.history_blocks = matched_history_blocks
    install_constant_learning_rate()
    runpy.run_module("src.opsd.train_teacher", run_name="__main__")


if __name__ == "__main__":
    main()
