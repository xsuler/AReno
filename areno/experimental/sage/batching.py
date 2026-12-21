"""Bounded padded shapes for noncausal Sage decision requests."""

MAX_TOKENS = 32768
BUCKETS = (128, 256, 512, 768, 1024, 1536)


def graph_budget(free_mib):
    # Includes reusable graph-pool blocks, large attention workspaces and output copies.
    return max(BUCKETS[-1], min(6144, (int(free_mib) - 1024) // 512 * 512))


def chunks(lengths, budget):
    """Group by length, preserving indices. Keep every question in one atomic prefill."""
    if budget < BUCKETS[-1] or not lengths or any(not 1 <= n <= MAX_TOKENS for n in lengths):
        raise ValueError("Invalid prompt size")
    groups = {}
    for i, n in enumerate(lengths):
        if n > BUCKETS[-1]:
            # Avoid padding a long request or retaining one CUDA graph for every width.
            yield [i], 1, n
            continue
        width = next(w for w in BUCKETS if w >= n)
        groups.setdefault(width, []).append(i)
    for width, indices in groups.items():
        limit = 1 << (budget // width).bit_length() - 1
        for offset in range(0, len(indices), limit):
            portion = indices[offset : offset + limit]
            size = 1 << (len(portion) - 1).bit_length()
            yield portion, size, width
