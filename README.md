# 0/1 Knapsack Blitz: Fastest Solver Wins

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/baburousaburo-a11y/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/baburousaburo-a11y/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in Python 3.13 (standard library only), built for the
[make.fun bounty](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

The program reads one batch of knapsack instances from `/input/<id>.in` (or
`$MAKEFUN_INPUT_DIR`) and writes one optimal total value per case to
`/output/<id>.out` (or `$MAKEFUN_OUTPUT_DIR`). Per case it picks the cheapest
exact method for the bounds that case meets: all-items-fit sum,
meet-in-the-middle (n ≤ 30), DP over capacities, DP over values, or a
Pareto-frontier fallback — with fast parsing (`bytes.split` + `map(int, ...)`)
and list-comprehension DP loops, because the score is CPU time.

Run it with:

```
python3.13 -P -s main.py
```

- `main.py` — the whole solver: file I/O contract, fast parsing, per-case dispatch, and the exact algorithms.

All four public examples reproduce their reference outputs byte-identically,
and the solver was stress-tested against brute force (615/615 cases match in
the builder's suite, plus 240/240 in the fix pass).
