"""Exact set cover, minimum subsets, least CPU.

Branch and bound over bitmasks with:
- dominated-set removal and essential-set forcing,
- greedy upper bound, then iterative deepening on the answer k
  (decision problem: can k sets cover?) which prunes far harder
  than plain optimisation search,
- branching on the uncovered element with fewest covering sets,
- bit_count() popcounts and memoised failed (covered, k) states.
"""
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks):
    full = (1 << U) - 1
    masks = [m for m in set(masks) if m]
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop dominated masks: keep only maximal ones.
    masks.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in masks:
        if not any(m | k == k for k in keep):
            keep.append(m)
    masks = keep

    # Greedy upper bound.
    covered, greedy = 0, 0
    while covered != full:
        best = max(masks, key=lambda m: (m & ~covered).bit_count())
        covered |= best
        greedy += 1

    by_elem = [[] for _ in range(U)]
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            by_elem[b.bit_length() - 1].append(m)
            mm ^= b
    max_size = max(m.bit_count() for m in masks)

    # Memoised failed (covered, k) states prune repeated subtrees.
    failed = set()

    def can(covered, k):
        """True if k more sets can finish the cover."""
        if covered == full:
            return True
        if k == 0:
            return False
        unc = full & ~covered
        if unc.bit_count() > k * max_size:
            return False
        key = (covered, k)
        if key in failed:
            return False
        # Branch on uncovered element with fewest options.
        pick_opts = None
        mm = unc
        while mm:
            b = mm & -mm
            opts = by_elem[b.bit_length() - 1]
            if pick_opts is None or len(opts) < len(pick_opts):
                pick_opts = opts
                if len(opts) <= 1:
                    break
            mm ^= b
        for m in sorted(pick_opts, key=lambda m: -(m & unc).bit_count()):
            if can(covered | m, k - 1):
                return True
        failed.add(key)
        return False

    # Iterative deepening from a lower bound up to greedy.
    lower = -(-U // max_size)
    for k in range(lower, greedy + 1):
        failed.clear()
        if can(0, k):
            return k
    return greedy


def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    t = next(it)
    out = []
    for _ in range(t):
        U = next(it)
        M = next(it)
        masks = []
        for _ in range(M):
            k = next(it)
            mask = 0
            for _ in range(k):
                mask |= 1 << next(it)
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out))


if __name__ == "__main__":
    main()
