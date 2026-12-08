# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack solver for the make.fun "0/1 Knapsack Blitz" bounty.

Reads a batch of cases from /input/<id>.in (the only file in /input) and
writes one answer line per case to /output/<id>.out.  When /input holds no
file (local runs) it reads stdin and writes stdout instead.

Per case the solver picks the cheapest exact method for the shape at hand:
  * every usable item fits  -> answer is the sum of their values (O(n));
  * weight DP  (n * W small) -> classic 0/1 DP over capacities, driven by
    single-pass list comprehensions (no per-cell Python loop);
  * value DP   (n * sumV small) -> 0/1 DP over values (min weight for an
    exact value), answer scanned down from the total value;
  * meet in the middle (n <= 32) -> split, enumerate, Pareto-prune one
    half, binary-search the other;
  * Pareto-frontier DP as a defensive fallback for any shape outside the
    guaranteed bounds.
Only zero-value items, overweight items, and zero-weight items (banked
directly) are removed beforehand; no dominance pruning is applied, since
it is unsound for 0/1 knapsack (see solve_case).  All methods are
exact; nothing here is a heuristic or approximation.
Standard library only, deterministic, no network, no file access beyond
the single input file and the single output file.
"""

import os
import sys
from bisect import bisect_right

INF = 1 << 62


def solve_weight_dp(items, W):
    """0/1 DP over capacities. dp[w] = best value with total weight <= w.

    Two inner engines, picked by W: a plain descending loop wins while W
    is small (the slice trick's per-item setup dominates there); above
    ~256 the single-pass list-comprehension update wins by a wide margin
    (measured crossover near W=500; 256 sits safely on the loop's side).
    Both are the same recurrence, verified against brute force."""
    dp = [0] * (W + 1)
    if W <= 256:
        d = dp
        for wi, vi in items:
            for w in range(W, wi - 1, -1):
                nv = d[w - wi] + vi
                if nv > d[w]:
                    d[w] = nv
        return dp[W]
    for wi, vi in items:
        # Every read on the right-hand side sees the pre-item dp: the
        # comprehension list is fully built before the slice assignment.
        dp[wi:] = [a if a >= b + vi else b + vi
                   for a, b in zip(dp[wi:], dp[:W + 1 - wi])]
    return dp[W]


def solve_value_dp(items, W, sumV):
    """0/1 DP over values. dp[v] = min weight achieving exactly value v."""
    dp = [INF] * (sumV + 1)
    dp[0] = 0
    cur = 0
    for wi, vi in items:
        hi = cur + vi
        if hi > sumV:
            hi = sumV
        # Values above cur are unreachable so far (INF); values below vi
        # cannot use this item.  Only [vi, hi] can change.
        dp[vi:hi + 1] = [a if a <= b else b
                         for a, b in zip(dp[vi:hi + 1],
                                         [x + wi for x in dp[:hi + 1 - vi]])]
        cur = hi
    for v in range(sumV, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def solve_mitm(items, W):
    """Meet in the middle: enumerate both halves, Pareto-prune the right
    half, then binary-search it for every left subset."""
    h = len(items) // 2
    right = [(0, 0)]
    for w, v in items[h:]:
        right += [(ww + w, vv + v) for ww, vv in right if ww + w <= W]
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            best = v
            rw.append(w)
            rv.append(v)
    left = [(0, 0)]
    for w, v in items[:h]:
        left += [(ww + w, vv + v) for ww, vv in left if ww + w <= W]
    ans = 0
    br = bisect_right
    for w, v in left:
        i = br(rw, W - w) - 1
        if i >= 0:
            t = v + rv[i]
            if t > ans:
                ans = t
    return ans


def solve_frontier(items, W):
    """Pareto-frontier DP: keep the list of (weight, value) pairs no other
    pair beats, merged item by item.  Exact; used only outside the four
    guaranteed bounds."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(fw + w, fv + v) for fw, fv in frontier if fw + w <= W]
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                new.append((fw, fv))
        frontier = new
    return frontier[-1][1] if frontier else 0


def solve_case(items, W, base):
    """items: usable (weight, value) pairs with 0 < weight <= W and
    value > 0.  base: value already banked from zero-weight items.

    NOTE: no dominance pruning here.  Pairwise dominance ("drop item i
    when another item is lighter and at least as valuable") is UNSOUND
    for 0/1 knapsack: the dominating item may already be used in the
    optimal set, so the dominated item can still be essential.  E.g.
    (27,7), (27,8), (206,5) with W=791: (27,8) dominates (206,5), yet
    the optimum 20 needs all three.  Only zero-value and overweight
    items are dropped, which is safe."""
    n = len(items)
    if n == 0:
        return base
    sumV = 0
    for _, v in items:
        sumV += v
    costW = n * W
    costV = n * sumV
    if costW <= 2000000 and costW <= costV:
        return base + solve_weight_dp(items, W)
    if costV <= 2000000:
        return base + solve_value_dp(items, W, sumV)
    if n <= 32:
        return base + solve_mitm(items, W)
    if costW <= 8000000:
        return base + solve_weight_dp(items, W)
    return base + solve_frontier(items, W)


def solve_all(nums):
    """Parse the whole batch (list of ints) and return answer lines."""
    T = nums[0]
    p = 1
    out = []
    for _ in range(T):
        N = nums[p]
        W = nums[p + 1]
        p += 2
        base = 0
        uw = 0  # total weight of usable items
        uv = 0  # total value of usable items
        items = []
        ap = items.append
        for _ in range(N):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w > W:
                continue
            if w == 0:
                base += v
                continue
            if v == 0:
                continue
            uw += w
            uv += v
            ap((w, v))
        if uw <= W:
            # Bound (4): every usable item fits, take them all.
            out.append(base + uv)
        else:
            out.append(solve_case(items, W, base))
    return out


def main():
    try:
        names = os.listdir('/input')
    except OSError:
        names = []
    in_files = sorted(n for n in names if n.endswith('.in')) or sorted(names)
    if in_files:
        inpath = os.path.join('/input', in_files[0])
        with open(inpath, 'rb') as f:
            data = f.read()
        outname = os.path.splitext(in_files[0])[0] + '.out'
        os.makedirs('/output', exist_ok=True)
        outpath = os.path.join('/output', outname)
    else:
        data = sys.stdin.buffer.read()
        outpath = None
    nums = list(map(int, data.split()))
    ans = solve_all(nums) if nums else []
    text = '\n'.join(map(str, ans))
    if text:
        text += '\n'
    if outpath is not None:
        with open(outpath, 'wb') as f:
            f.write(text.encode())
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
