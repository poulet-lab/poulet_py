try:
    from collections.abc import Sequence
    from heapq import heapify, heappop, heappush
    from random import shuffle
    from typing import Literal, TypeVar
except ImportError as e:
    raise ImportError("""
Missing 'tools' module. Install options:
- Module:       pip install poulet_py[tools]
- Full:         pip install poulet_py[all]
""") from e

T = TypeVar("T")


def _shuffle_with_limit(l: list[T], max_consecutive: int) -> list[T]:
    groups = []

    # Group equal items without requiring them to be hashable
    for item in l:
        for group in groups:
            if item == group[0]:
                group[1] += 1
                break
        else:
            groups.append([item, 1, len(groups)])

    # Max-heap using negative counts
    heap = [(-count, idx, item) for item, count, idx in groups]
    heapify(heap)

    result = []
    previous = None
    consecutive = 0

    while heap:
        count, idx, item = heappop(heap)

        if item == previous and consecutive >= max_consecutive:
            if not heap:
                raise ValueError("Cannot satisfy max_consecutive")

            next_count, next_idx, next_item = heappop(heap)
            heappush(heap, (count, idx, item))

            count, idx, item = next_count, next_idx, next_item

        result.append(item)

        if item == previous:
            consecutive += 1
        else:
            previous = item
            consecutive = 1

        count += 1
        if count < 0:
            heappush(heap, (count, idx, item))

    return result


def repeat(
    l: Sequence[T],
    n: int,
    *,
    mode: Literal["random", "sequential"] = "random",
    max_consecutive: int | None = None,
) -> Sequence[T]:
    if len(l) == 0:
        return l

    if n < 0:
        raise ValueError("n must be >= 0")

    if mode not in ("random", "sequential"):
        raise ValueError(f"Invalid mode '{mode}'. Choose 'random' or 'sequential'.")

    if max_consecutive is not None and max_consecutive < 1:
        raise ValueError("max_consecutive must be >= 1")

    _l = list(l) * n

    if mode == "sequential":
        return _l

    if max_consecutive is None:
        shuffle(_l)
        return _l

    return _shuffle_with_limit(_l, max_consecutive)
