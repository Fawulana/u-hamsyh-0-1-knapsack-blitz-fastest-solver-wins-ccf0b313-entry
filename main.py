# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack solver for the make.fun "0/1 Knapsack Blitz" bounty.

Reads a batch of cases from /input/<id>.in (the only file in /input) and
writes one answer line per case to /output/<id>.out.  When /input holds no
file (local runs) it reads stdin and writes stdout instead.

Per case the solver picks the cheapest exact method for the shape at hand:
  * every usable item fits  -> answer is the sum of their values (O(n));
  * weight DP  -> SWAR packed-field DP: dp[w] values are packed as lanes
    of one Python bigint and each item updates all lanes at once with a
    handful of bigint ops (shift/add/compare-select via guard bits);
  * value DP   -> the same SWAR idea over values (dp[v] = min weight),
    with an INF sentinel for unreachable values;
  * meet in the middle (n <= 32) -> branch and bound first (exact
    fractional-knapsack bounds, small node budget), meet in the middle
    as the fallback for shapes whose bound cannot prune (near-proportional
    values);
  * Pareto-frontier DP as a defensive fallback for any shape outside the
    guaranteed bounds.
  * equal-weight grouping: when many items share few weights, only the
    best few of each weight can ever be used (exchange argument), so the
    rest are dropped before the DP.
Only zero-value items, overweight items, and zero-weight items (banked
directly) are removed beforehand; no dominance pruning is applied, since
it is unsound for 0/1 knapsack.  All methods are exact; nothing here is
a heuristic or approximation.
Standard library only, deterministic, no network, no file access beyond
the single input file and the single output file.
"""

import os
import sys
from bisect import bisect_right

INF = 1 << 62


def _ones(nlanes, B):
    """Integer with the value 1 in the lowest bit of every B-bit lane."""
    return ((1 << (nlanes * B)) - 1) // ((1 << B) - 1)


def _frac_bound(items, W, maxv):
    """Ceiling of the fractional-knapsack (LP) value: a valid upper bound
    on the integer optimum.  Items are sorted by value density with a
    float key, then the order is verified exactly (adjacent integer
    cross-products); any misorder falls back to None so the caller uses
    the sum of values instead.  Returns None on fallback."""
    order = sorted(items, key=lambda p: p[1] / p[0], reverse=True)
    for i in range(len(order) - 1):
        w1, v1 = order[i]
        w2, v2 = order[i + 1]
        if v1 * w2 < v2 * w1:
            return None
    rem = W
    tot = 0
    for w, v in order:
        if w <= rem:
            rem -= w
            tot += v
        else:
            # Fractional fill of this item; ceiling so the bound stays
            # above the true fractional value.
            return tot + (rem * v + w - 1) // w
    return tot


def solve_weight_swar(items, W, sumV, maxv):
    """0/1 DP over capacities, SWAR-packed.  dp[w] = best value with total
    weight <= w, one B-bit lane per capacity.  B is sized from a
    fractional-knapsack upper bound UB on the optimum: every lane value
    ever held is <= UB (feasible sets only), and the intermediate
    (dp + vi) lanes are <= UB + maxv, so B = bitlen(UB + maxv) + 1 keeps
    every lane below 2**(B-1) and the top bit of each lane free as a
    guard bit for the per-lane max (diff top bit = 1 iff dp >= cand,
    with no borrow ever crossing a lane)."""
    if len(items) > 20:
        ub = _frac_bound(items, W, maxv)
    else:
        ub = None
    if ub is None:
        ub = sumV
    B = (ub + maxv).bit_length() + 1
    nlanes = W + 1
    full = (1 << (nlanes * B)) - 1
    ones = _ones(nlanes, B)
    H = ones << (B - 1)          # guard bit of every lane
    lane_mask = (1 << B) - 1
    dp = 0
    for wi, vi in items:
        # Add vi to every lane, then shift: lanes below wi come out 0
        # (max keeps dp there), so no per-item low-lane mask is needed.
        cand = ((dp + vi * ones) << (wi * B)) & full
        d = (dp | H) - cand
        m = d & H
        m = m - (m >> (B - 1))              # expand guard bits to lanes
        dp = cand ^ ((dp ^ cand) & m)
    return (dp >> (W * B)) & lane_mask


def solve_value_swar(items, W, sumV, sumW):
    """0/1 DP over values, SWAR-packed.  dp[v] = min weight achieving
    exactly value v (INF when unreachable).  Lanes are B bits, B sized
    to cover the sentinel INF = sumW + 1, any lane value INF + one
    weight (<= 2*sumW + 1), and the comparison constant W + 1 used by
    the final extraction.  Low lanes (below vi) are set to INF, never 0,
    so min() cannot take a spurious 0; the per-value INF mask is cached
    per distinct vi."""
    B = max((sumW + 1).bit_length(), (W + 1).bit_length()) + 2
    nlanes = sumV + 1
    full = (1 << (nlanes * B)) - 1
    ones = _ones(nlanes, B)
    H = ones << (B - 1)
    INF = sumW + 1
    infones = INF * ones
    lowinf = {}
    dp = infones - INF                    # lane 0 = 0, rest INF
    for wi, vi in items:
        s = vi * B
        li = lowinf.get(vi)
        if li is None:
            li = INF * (((1 << s) - 1) // ((1 << B) - 1))
            lowinf[vi] = li
        cand = (((dp + wi * ones) << s) | li) & full
        # per-lane min(dp, cand): diff top bit = 1 iff cand >= dp
        d = (cand | H) - dp
        m = d & H
        m = m - (m >> (B - 1))              # expand guard bits to lanes
        dp = cand ^ ((dp ^ cand) & m)
    # Topmost lane with value <= W: compare every lane against W + 1.
    y = (W + 1) * ones
    d = (dp | H) - y
    bad = (d & H) >> (B - 1)                # bit i*B = 1 iff lane i > W
    good = ones ^ bad                       # bit i*B = 1 iff lane i <= W
    return (good.bit_length() - 1) // B


class _Abort(Exception):
    pass


def solve_bandb(items, W, budget=3000):
    """Exact branch and bound (density order, exact integer fractional
    bounds).  Returns the optimum, or raises _Abort when the node budget
    is spent (caller falls back to meet in the middle)."""
    it = sorted(items, key=lambda p: (-p[1] / p[0], -p[1]))
    n = len(it)
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i, (w, v) in enumerate(it):
        pw[i + 1] = pw[i] + w
        pv[i + 1] = pv[i] + v
    best = [0]
    rem = W
    for w, v in it:  # greedy incumbent
        if w <= rem:
            rem -= w
            best[0] += v
    nodes = [0]
    br = bisect_right

    def dfs(i, remW, val):
        nodes[0] += 1
        if nodes[0] > budget:
            raise _Abort
        if i == n or remW == 0:
            if val > best[0]:
                best[0] = val
            return val
        # Fractional upper bound of items[i:] within remW (exact ints).
        j = br(pw, pw[i] + remW) - 1
        if j > i:
            addV = pv[j] - pv[i]
            leftW = remW - (pw[j] - pw[i])
        else:
            addV = 0
            leftW = remW
            j = i
        if j < n:
            wj, vj = it[j]
            if (val + addV) * wj + leftW * vj <= best[0] * wj:
                return best[0]
        elif val + addV <= best[0]:
            return best[0]
        w, v = it[i]
        r = val
        if w <= remW:
            t = dfs(i + 1, remW - w, val + v)
            if t > r:
                r = t
        t = dfs(i + 1, remW, val)
        if t > r:
            r = t
        if r > best[0]:
            best[0] = r
        return r

    dfs(0, W, 0)
    return best[0]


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


def _group_equal_weights(items, W):
    """For each weight, only the best floor(W/w) values can ever be used
    (exchange argument: in an optimal set, k items of one weight are the
    k most valuable of that weight).  Drops the rest."""
    byw = {}
    for w, v in items:
        g = byw.get(w)
        if g is None:
            byw[w] = [v]
        else:
            g.append(v)
    out = []
    ap = out.append
    for w, vs in byw.items():
        t = W // w
        if len(vs) > t:
            vs.sort(reverse=True)
            vs = vs[:t]
        for v in vs:
            ap((w, v))
    return out


def solve_case(items, W, base):
    """items: usable (weight, value) pairs with 0 < weight <= W and
    value > 0.  base: value already banked from zero-weight items.

    NOTE: no dominance pruning here.  Pairwise dominance ("drop item i
    when another item is lighter and at least as valuable") is UNSOUND
    for 0/1 knapsack: the dominating item may already be used in the
    optimal set, so the dominated item can still be essential.  Only
    zero-value and overweight items are dropped, which is safe."""
    n = len(items)
    if n == 0:
        return base
    # Many items sharing few weights: group first (exact, see above).
    if n > 500 and n > 4 * W and W <= 4096:
        items = _group_equal_weights(items, W)
        n = len(items)
        if n == 0:
            return base
    sumV = 0
    sumW = 0
    maxv = 0
    for w, v in items:
        sumV += v
        sumW += w
        if v > maxv:
            maxv = v
    if sumW <= W:
        # Grouping dropped items, so the reduced set may now all fit.
        return base + sumV
    costW = n * (W + 1)
    costV = n * (sumV + 1)
    if costW <= 2000000 and costW <= costV:
        return base + solve_weight_swar(items, W, sumV, maxv)
    if costV <= 2000000:
        return base + solve_value_swar(items, W, sumV, sumW)
    if n <= 32:
        try:
            return base + solve_bandb(items, W)
        except _Abort:
            return base + solve_mitm(items, W)
    if costW <= 8000000:
        return base + solve_weight_swar(items, W, sumV, maxv)
    return base + solve_frontier(items, W)


def solve_all(nums):
    """Parse the whole batch (list of ints) and return answer lines."""
    T = nums[0]
    p = 1
    out = []
    ap = out.append
    for _ in range(T):
        N = nums[p]
        W = nums[p + 1]
        p += 2
        # First pass over the raw numbers: sums only, no item list.
        # (The common all-fit cases never need the list at all.)
        base = 0
        uw = 0
        uv = 0
        q = p
        for _ in range(N):
            w = nums[q]
            v = nums[q + 1]
            q += 2
            if w > W:
                continue
            if w == 0:
                base += v
                continue
            if v == 0:
                continue
            uw += w
            uv += v
        if uw <= W:
            # Bound (4): every usable item fits, take them all.
            ap(base + uv)
            p = q
            continue
        # Second pass: build the usable-item list for the solver.
        items = []
        iap = items.append
        q = p
        for _ in range(N):
            w = nums[q]
            v = nums[q + 1]
            q += 2
            if 0 < w <= W and v > 0:
                iap((w, v))
        p = q
        ap(solve_case(items, W, base))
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
