# SPDX-License-Identifier: MIT
"""Exact 0/1 knapsack solver for the make.fun "0/1 Knapsack Blitz" bounty.

Reads a batch of cases from /input/<id>.in (the only file in /input) and
writes one answer line per case to /output/<id>.out.  When /input holds no
file (local runs) it reads stdin and writes stdout instead.

Round 3 (tuning): same exact methods as round 2, with the measured
hot spots cut down:
  * branch and bound runs on a small probe budget (1500 nodes weight /
    value branches, 1200 in the MITM branch) and is skipped in the value
    branch for n > 150 (it never solves there); its prefix sums use
    itertools.accumulate and its dfs binds its tables as locals;
  * meet in the middle prunes each half to its Pareto frontier during
    enumeration (exact: a dominated subset can never join an optimum)
    and combines the halves with a one-pass sweep instead of a bisect
    per left subset;
  * equal-weight grouping keeps the top values with heapq.nlargest
    instead of a full sort of every bucket;
  * the small-case parse is a single pass that also hands its sums to
    solve_case;
  * the vectorized parse answers the all-fit case from C-level sums
    first, and the slow path scans for the all-fit case with an early
    exit instead of building an items list it then throws away;
  * the SWAR lane constants are cached per (lanes, bits).

Per case the solver picks the cheapest exact method for the shape at hand:
  * every usable item fits  -> answer is the sum of their values (O(n));
  * weight DP  -> SWAR packed-field DP: dp[w] values are packed as lanes
    of one Python bigint and each item updates all lanes at once with a
    handful of bigint ops (shift/add/compare-select via guard bits);
    before the SWAR, an exact branch and bound is tried first (small node
    budget): on the shapes where the fractional-knapsack bound is tight
    it solves the case outright in a few hundred nodes, far faster than
    the DP; on abort the SWAR runs as before;
  * value DP   -> the same SWAR idea over values (dp[v] = min weight),
    with an INF sentinel for unreachable values; when few distinct
    values occur and many items share them, a grouped divide-and-conquer
    min-plus convolution (exact: equal-value items are taken lightest
    first, the prefix sums are convex, so the argmin is monotone) beats
    the SWAR, and is chosen by a measured cost model;
  * meet in the middle (n <= 32) -> branch and bound first (exact
    fractional-knapsack bounds, small node budget), meet in the middle
    as the fallback for shapes whose bound cannot prune (near-proportional
    values); subsets are encoded as single ints (weight << 36 | value)
    so enumeration, sorting and binary search all run on plain ints;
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
from heapq import nlargest
from itertools import accumulate
from operator import itemgetter

INF = 1 << 62

# Cache of SWAR lane constants keyed by (lanes, bits): (ones, guard, full,
# lane_mask).  The same (W, B) recurs across the many small cases of a
# batch, and rebuilding the big ints each time is pure overhead.
_SWAR_CACHE = {}


def _swar_consts(nlanes, B):
    key = (nlanes, B)
    c = _SWAR_CACHE.get(key)
    if c is None:
        ones = ((1 << (nlanes * B)) - 1) // ((1 << B) - 1)
        c = (ones, ones << (B - 1), (1 << (nlanes * B)) - 1, (1 << B) - 1)
        _SWAR_CACHE[key] = c
    return c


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
    ones, H, full, lane_mask = _swar_consts(nlanes, B)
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
    ones, H, full, _lm = _swar_consts(nlanes, B)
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


def _solve_value_dc(byv, W, sumV, sumW):
    """Min-weight DP over values, grouped by equal value.  Within a value
    class the k lightest weights are optimal (exchange argument), so the
    class transition is a min-plus convolution with the convex prefix-sum
    sequence P; the argmin over SOURCE positions is monotone (Monge), so
    divide-and-conquer applies.  Exact.  byv maps value -> list of
    weights of the items with that value."""
    INF = sumW + 1
    dp = [INF] * (sumV + 1)
    dp[0] = 0
    for v0, ws in byv.items():
        ws.sort()
        P = [0]
        s = 0
        for w in ws:
            s += w
            P.append(s)
        m = len(ws)
        ndp = [INF] * (sumV + 1)
        dpL = dp
        PL = P
        for r in range(v0):
            K = (sumV - r) // v0
            if K < 0:
                continue
            chain = [dpL[r + k * v0] for k in range(K + 1)]
            nchain = [INF] * (K + 1)
            # Iterative D&C: (lo, hi, slo, shi); the optimal source
            # position for target k is nondecreasing in k.
            stack = [(0, K, 0, K)]
            while stack:
                lo, hi, slo, shi = stack.pop()
                if lo > hi:
                    continue
                mid = (lo + hi) // 2
                s_lo = slo
                tmp = mid - m
                if tmp > s_lo:
                    s_lo = tmp
                s_hi = mid if mid < shi else shi
                best = INF
                bests = s_lo
                for sidx in range(s_lo, s_hi + 1):
                    cand = chain[sidx] + PL[mid - sidx]
                    if cand < best:
                        best = cand
                        bests = sidx
                nchain[mid] = best
                stack.append((lo, mid - 1, slo, bests))
                stack.append((mid + 1, hi, bests, shi))
            for k in range(K + 1):
                ndp[r + k * v0] = nchain[k]
        dp = ndp
    for v in range(sumV, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def solve_value(items, W, sumV, sumW):
    """0/1 DP over values: the grouped divide-and-conquer engine when the
    measured cost model says it beats the SWAR (few distinct values, many
    items, large total value), else the SWAR-packed engine."""
    n = len(items)
    if n < 150 or sumV < 400:
        return solve_value_swar(items, W, sumV, sumW)
    byv = {}
    for w, v in items:
        g = byv.get(v)
        if g is None:
            byv[v] = [w]
        else:
            g.append(w)
    D = len(byv)
    B = max((sumW + 1).bit_length(), (W + 1).bit_length()) + 2
    L = sumV.bit_length()
    # D&C work is ~D * sumV * L scans; SWAR work is ~n * sumV * B / 30
    # limb ops.  The gate below (fitted on measured shapes) picks D&C
    # only where it is at least ~2x faster, with an absolute scan cap.
    if (D * sumV * L <= 150000 and 400 * D * L < n * B):
        return _solve_value_dc(byv, W, sumV, sumW)
    return solve_value_swar(items, W, sumV, sumW)


class _Abort(Exception):
    pass


def solve_bandb(items, W, budget=3000):
    """Exact branch and bound (density order, exact integer fractional
    bounds).  Returns the optimum, or raises _Abort when the node budget
    is spent (caller falls back to another exact method).  The density
    order is verified exactly (adjacent integer cross-products); a
    misorder aborts too, so the fractional bound is never used unsoundly
    (a wrong order could understate the LP bound and prune the optimum).
    """
    it = sorted(items, key=lambda p: (-p[1] / p[0], -p[1]))
    for i in range(len(it) - 1):
        w1, v1 = it[i]
        w2, v2 = it[i + 1]
        if v1 * w2 < v2 * w1:
            raise _Abort
    n = len(it)
    # Prefix sums via accumulate (C-level) instead of a Python loop.
    pw = [0] + list(accumulate(map(itemgetter(0), it)))
    pv = [0] + list(accumulate(map(itemgetter(1), it)))
    best = [0]
    rem = W
    for w, v in it:  # greedy incumbent
        if w <= rem:
            rem -= w
            best[0] += v
    nodes = [0]
    br = bisect_right

    def dfs(i, remW, val, pw=pw, pv=pv, it=it, n=n, br=br, best=best,
            nodes=nodes, budget=budget):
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
    half, then combine with a one-pass sweep.  Subsets are encoded as one
    int each, key = (weight << 36) | value: values total at most
    32 * 10**9 < 2**36 for n <= 32, so adding two keys never carries into
    the weight field, and keys sort lexicographically by (weight, value).
    Pruning during enumeration is exact: a subset dominated (heavier and
    no more valuable) by another subset of the same processed items can
    never join an optimum, since the same completion added to the
    dominator is at least as good.  The sweep works because the left
    half comes out weight-sorted, so the remaining capacity only shrinks
    and the pointer into the right frontier only moves down."""
    M = (1 << 36) - 1

    def _enum_prune(half):
        cur = [0]
        for w, v in half:
            a = (w << 36) | v
            lim = ((W - w + 1) << 36) - 1  # key <= lim <=> weight <= W - w
            cur += [x + a for x in cur if x <= lim]
            cur.sort()
            pr = []
            best = -1
            for x in cur:
                vv = x & M
                if vv > best:
                    best = vv
                    pr.append(x)
            cur = pr
        return cur

    right = _enum_prune(items[len(items) // 2:])
    rw = [x >> 36 for x in right]
    left = _enum_prune(items[:len(items) // 2])  # weight-sorted
    ans = 0
    j = len(rw) - 1
    for x in left:
        w = x >> 36
        v = x & M
        lim = W - w
        while j >= 0 and rw[j] > lim:
            j -= 1
        if j >= 0:
            t = v + (right[j] & M)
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
    k most valuable of that weight).  Drops the rest.  The top values
    per weight come from heapq.nlargest, which beats sorting a bucket
    that is much larger than the number kept."""
    buckets = [[] for _ in range(W + 1)]
    apps = [b.append for b in buckets]
    for w, v in items:
        apps[w](v)
    out = []
    ap = out.append
    for w in range(1, W + 1):
        vs = buckets[w]
        if not vs:
            continue
        t = W // w
        if len(vs) > t:
            vs = nlargest(t, vs)
        for v in vs:
            ap((w, v))
    return out


def solve_case(items, W, base, sums=None):
    """items: usable (weight, value) pairs with 0 < weight <= W and
    value > 0.  base: value already banked from zero-weight items.
    sums: optional (sumV, sumW, maxv) over items, to skip recomputing
    them (the caller may already have them).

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
        sums = None
    if sums is None:
        sumV = 0
        sumW = 0
        maxv = 0
        for w, v in items:
            sumV += v
            sumW += w
            if v > maxv:
                maxv = v
    else:
        sumV, sumW, maxv = sums
    if sumW <= W:
        # Grouping dropped items, so the reduced set may now all fit.
        return base + sumV
    costW = n * (W + 1)
    costV = n * (sumV + 1)
    if costW <= 2000000 and costW <= costV:
        # Weight-DP branch.  Branch and bound first on a small probe
        # budget: where the fractional bound is tight it solves the case
        # in a few hundred nodes (measured: 250-item sparse case in 554
        # nodes, 0.8 ms vs 12 ms for the SWAR); on abort the SWAR runs.
        # The probe is 1500 nodes: every measured solvable shape needs
        # at most ~900, while the hopeless shapes (near-proportional
        # values, ~13k nodes) abort cheaply instead of burning 2500.
        if 10000 <= costW and n <= 600:
            try:
                return base + solve_bandb(items, W, budget=1500)
            except _Abort:
                pass
        return base + solve_weight_swar(items, W, sumV, maxv)
    if costV <= 2000000:
        # Value-DP branch.  Same speculative branch and bound, smaller
        # scope: it solves the small-value shapes (values 0..10, n <=
        # 150) in ~100-500 nodes; the large-n small-value shapes (the
        # 500-item values-1..4 cases) never solve in B&B, so they skip
        # the probe entirely and go straight to the value DP.
        if 10000 <= costV and n <= 150:
            try:
                return base + solve_bandb(items, W, budget=1500)
            except _Abort:
                pass
        return base + solve_value(items, W, sumV, sumW)
    if n <= 32:
        try:
            return base + solve_bandb(items, W, budget=1200)
        except _Abort:
            return base + solve_mitm(items, W)
    if costW <= 8000000:
        return base + solve_weight_swar(items, W, sumV, maxv)
    return base + solve_frontier(items, W)


def solve_all(nums):
    """Parse the whole batch (list of ints) and return answer lines.
    The per-case work is vectorized where C can do it: the weights and
    values are sliced out of the flat list, and min/max/sum run in C;
    the usable-item list is built by one list comprehension."""
    T = nums[0]
    p = 1
    out = []
    ap = out.append
    for _ in range(T):
        N = nums[p]
        W = nums[p + 1]
        p += 2
        if N < 32:
            # Small case: one pass builds the usable items and tracks
            # the sums, so no second pass and no recomputation in
            # solve_case is needed.
            base = 0
            uw = 0
            uv = 0
            maxv = 0
            items = []
            iap = items.append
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
                if v > maxv:
                    maxv = v
                iap((w, v))
            p = q
            if uw <= W:
                ap(base + uv)
                continue
            ap(solve_case(items, W, base, (uv, uw, maxv)))
            continue
        q = p + 2 * N
        ws = nums[p:q:2]
        vs = nums[p + 1:q:2]
        uw = sum(ws)
        if uw <= W:
            # Every weight is >= 0, so the total bounds each one: every
            # usable item fits, zero-weight items included.
            ap(sum(vs))
            p = q
            continue
        if max(ws) <= W and min(ws) > 0:
            # Every item is usable and has positive weight.
            items = [(w, v) for w, v in zip(ws, vs) if v > 0]
            if items:
                sums = (sum(map(itemgetter(1), items)),
                        sum(map(itemgetter(0), items)),
                        max(map(itemgetter(1), items)))
            else:
                sums = (0, 0, 0)
            ap(solve_case(items, W, 0, sums))
            p = q
            continue
        # Slow path: some overweight items or zero-weight items.
        # Scan first: if every usable item fits, the answer is the sum
        # of their values and no items list is needed.  The scan bails
        # out as soon as the usable weight exceeds W (a few hundred
        # items on the sparse shapes), so it costs ~nothing when the
        # case does need the DP.
        sw = 0
        sv = 0
        base = 0
        fits = True
        for w, v in zip(ws, vs):
            if w == 0:
                base += v
                continue
            if w > W or v == 0:
                continue
            sw += w
            if sw > W:
                fits = False
                break
            sv += v
        if fits:
            ap(base + sv)
            p = q
            continue
        items = [(w, v) for w, v in zip(ws, vs) if 0 < w <= W and v > 0]
        base = 0
        if min(ws) == 0:
            base = sum(v for w, v in zip(ws, vs) if w == 0)
        if items:
            sums = (sum(map(itemgetter(1), items)),
                    sum(map(itemgetter(0), items)),
                    max(map(itemgetter(1), items)))
        else:
            sums = (0, 0, 0)
        if sums[1] <= W:
            ap(base + sums[0])
        else:
            ap(solve_case(items, W, base, sums))
        p = q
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
