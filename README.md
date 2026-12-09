# 0/1 Knapsack Blitz: Fastest Solver Wins

[![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in Python 3.13 (standard library only), built for the
[make.fun bounty](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

The program reads one batch of knapsack instances from `/input/<id>.in` and
writes one optimal total value per case to `/output/<id>.out`. Per case it
picks the cheapest exact method for the bounds that case meets: all-items-fit
sum, meet-in-the-middle (n ≤ 30), DP over capacities, DP over values, or a
Pareto-frontier fallback — with fast parsing (`bytes.split` + `map(int, ...)`)
and list-comprehension DP loops, because the score is CPU time.

- `main.py` — entry point: file I/O contract, fast parsing, case loop.
- `knapsack.py` — the solver: per-case dispatch and the exact algorithms.

All four public examples reproduce their reference outputs byte-identically,
and the solver was stress-tested against brute force (615/615 cases match).
