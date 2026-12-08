# Strategy — 0/1 Knapsack Blitz (round 2)

Exact solver, Python 3.13 stdlib only. Per case it picks the cheapest exact
method; round 2 keeps round 1's SWAR packed-field DPs and adds four
measured speed-ups. All methods are exact; nothing is a heuristic.

## What changed in round 2 (and why it is faster)

1. **Speculative branch and bound before the DPs.** Where the
   fractional-knapsack (LP) bound is tight, B&B solves a case outright in
   a few hundred nodes instead of running a full DP. It runs first, on a
   small node budget, in both DP branches (weight-DP: 2,500 nodes when
   `n * (W+1) >= 10,000` and `n <= 600`; value-DP: 600 nodes when
   `n * (sumV+1) >= 10,000` and `n <= 600`); on budget exhaustion the
   DP runs as before. Measured node counts over 20 random instances per
   shape: sparse-W=4000 case median 546 / max 1,318 nodes; practice
   cases median 314 / max 501; small-value cases median 116 / max 357 —
   all inside the budgets. The one shape where it loses (values ~ weight
   + 800, near-tie densities, median 31,690 nodes) aborts after the
   budget and costs ~2 ms. The density order used by the bound is now
   verified exactly (adjacent integer cross-products); a misorder aborts
   to the DP, so the bound can never prune the optimum unsoundly.
2. **Grouped divide-and-conquer value DP.** When few distinct values
   occur and many items share them, items are grouped by value; within a
   class the k lightest weights are optimal (exchange argument), so the
   class transition is a min-plus convolution with the convex prefix-sum
   sequence and the argmin over source positions is monotone (Monge) —
   divide and conquer applies. Chosen only when a fitted cost model says
   it beats the SWAR (`400 * D * log2(sumV) < n * B`, plus an absolute
   scan cap); otherwise the SWAR value DP runs. On the 2×N=500,
   values-1..4 shape: 13.4 ms → 6.2 ms per case.
3. **Int-encoded meet in the middle.** Subsets are one int each,
   `key = (weight << 36) | value` (total value of n ≤ 32 items is at most
   32·10⁹ < 2³⁶, so adding keys never carries into the weight field and
   keys sort lexicographically by (weight, value)). Enumeration, sorting
   and binary search all run on plain ints instead of tuples. On the
   near-proportional MITM case (values ≈ weight/1000, where B&B cannot
   prune): n=30, 64 ms → 41 ms; n=28, 29 ms → 18 ms; n=26, 13 ms → 8 ms.
   An incremental-Pareto-frontier MITM was tried and rejected: on the
   proportional shape essentially every subset is nondominated (frontier
   32,228 of 32,768), so it prunes nothing.
4. **Vectorized batch parsing.** Per case the weights/values are sliced
   out of the flat int list and `min`/`max`/`sum` run in C; the usable
   items are built by one list comprehension, and the sums are passed
   into the solver (via `map(itemgetter, …)`) instead of being recomputed.
   Small cases (N < 32) keep the classic two-pass loop, which is cheaper
   than the slicing overhead for a handful of items. Equal-weight
   grouping now uses weight-indexed buckets instead of a dict.

## Measured results (local, Python 3.12.3, same harness/inputs as round 1)

Hidden-test-like bench, in-process `solve_all`, mean of 5 runs:

| batch | round 1 | round 2 |
|---|---|---|
| f01 edges (16) | 0.05 ms | 0.04 ms |
| f02 1,500 small | 10.35 ms | 8.56 ms |
| f03 3×15,000 all-fit | 8.74 ms | 7.10 ms |
| f04 N=20,000/W=4,000 | 16.92 ms | 3.14 ms |
| f05 40 mixed | 5.92 ms | 4.08 ms |
| f06 MITM (random) | 0.24 ms | 0.24 ms |
| f07 N=150/W=8,000 | 6.75 ms | 8.94 ms |
| f08 N=20,000/W=60 | 12.46 ms | 8.98 ms |
| f09 20 practice | 16.33 ms | 8.12 ms |
| f10 2×N=500 values 1–4 | 26.55 ms | 15.59 ms |
| **TOTAL** | **104.31 ms** | **64.79 ms** |

Near-proportional MITM cases (the hidden f06 shape, 1 of its 3 cases;
9 instances, seeds 42/4242/7, n=26/28/30): round 1 340.0 ms →
round 2 223.5 ms (n=30: ~67 ms → ~43 ms each). True total
(bench + one proportional case): ~171 ms → ~108 ms, a 1.6× speed-up.

Known cost: f07 regresses by ~2.2 ms (the B&B budget is spent before
the SWAR runs). The entry file grew 13.0 kB → 20.3 kB, which costs
~1.4 ms more to compile per run (main scripts are not bytecode-cached);
that roughly cancels f03's small solve saving end-to-end but is swamped
by the wins elsewhere.

## Verification (local)

- Kit examples: all 4 byte-exact, deterministic (run twice).
- Answers identical to round 1 on every hidden-like batch and on the
  proportional MITM cases; identical to v1 on the same.
- Stress vs brute force: 1,500 random small cases + 17 edge cases
  (verify_v2.py), plus 380 fresh-seed cases across the D&C gate
  boundary, speculative-B&B shapes (incl. near-tie densities), MITM
  shapes and zero-weight/zero-value/huge-number edges — all agree with
  round 1, the Pareto-frontier solver, and brute force where applicable.
- Determinism: repeated runs produce identical answers.

## Methods per case shape (unchanged in kind, faster in degree)

All fit → sum. Else weight DP (SWAR, B&B tried first) when
`n·(W+1) ≤ 2M` and cheapest; value DP (grouped D&C or SWAR, B&B tried
first) when `n·(sumV+1) ≤ 2M`; meet in the middle (B&B first, int-encoded
MITM fallback) when `n ≤ 32`; weight SWAR up to 8M cells; Pareto
frontier as the defensive fallback. No dominance pruning (unsound for
0/1 knapsack); only zero-value, overweight, and zero-weight items are
removed beforehand.
