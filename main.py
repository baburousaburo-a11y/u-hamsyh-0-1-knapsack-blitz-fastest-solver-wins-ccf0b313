"""Entry point for the 0/1 knapsack blitz solver.

Contract (from the competition rules, which override the brief's mention
of standard input/output):

  * The program reads ONE batch file from /input/<id>.in -- the only file
    in /input -- and writes its answers to /output/<id>.out.
  * Standard input is closed and standard output is not read, so this
    program never reads stdin and never prints its answers.
  * The output file's name is the input file's stem with a .out suffix
    (for example ex1-brief.in -> ex1-brief.out).

Input format: the first integer is T, the number of cases; each case is a
line "N W" followed by N lines "weight value".  The output is T lines,
one optimal total value per case, in input order, each on its own line.

For local testing only, the program also accepts two optional arguments:
`python3 main.py <input-file> <output-file>`.  With no arguments it
follows the grader contract exactly.  Nothing else about the program's
behaviour changes between the two modes: the same parsing, the same
solver, the same output bytes.

Speed matters here (the score is CPU time), so the whole input file is
read at once and split into integers in C (`bytes.split` + `map(int, ...)`),
the cases are walked with a single index over that integer list, and the
answers are joined and written in one go.  Only `os`, `sys`, and
`bisect` are imported, all from the standard library.
The solver lives in this same file: the entry is a single
self-contained main.py with no local module imports, so it runs
under the grader's `python3 -P -s` (safe path), which keeps the
script's directory off sys.path.
"""

import os
import sys
from bisect import bisect_right


"""Exact 0/1 knapsack solvers for the make.fun "0/1 Knapsack Blitz" bounty.

The task: for each case, choose a subset of the items, each taken at most
once, whose total weight is at most W, maximising the total value.  Every
answer must be the exact optimum, and the program is timed, so each case is
solved with the cheapest exact method that applies to it.

Why several methods?  No single exact method is fast for every shape of
case, and the competition guarantees that every case meets at least one of
four bounds (n counts the *usable* items, those with weight <= W):

  (1) n * W              <= 2,000,000   -> DP over capacities
  (2) n * total value    <= 2,000,000   -> DP over values
  (3) n <= 30                           -> meet in the middle
  (4) total weight of usable items <= W -> they all fit, answer is the sum

`solve_case` checks (4) first (it is O(n)), then estimates the cost of the
other three and runs the cheapest one.  A Pareto-frontier builder is kept
as a last resort so that a case is still answered exactly even if none of
the three cost estimates looks affordable (the guarantee says this cannot
happen, but a solver that crashes on an unexpected case scores zero).

Two preprocessing steps that look tempting are deliberately NOT done here,
because they are wrong for 0/1 knapsack (each item may be taken once, but
several items may be taken together):

  * Merging items of equal weight and keeping only the largest value.
    Counterexample: W = 4, items (weight 2, value 9) and (weight 2,
    value 5).  The optimum takes both, value 14.  Keeping only the
    (2, 9) item answers 9.  Wrong.

  * Dropping an item "dominated" by another item with weight <= and value
    >=.  Counterexample: W = 3, items (1, 10) and (2, 9).  The second item
    is dominated by the first, yet the optimum takes both, value 19;
    dropping the dominated item answers 10.  Wrong.

  The dominance argument fails because the dominating item may itself be
  in the optimal set, so the dominated item cannot be swapped in for it.
  (Dominance is safe for the fractional knapsack and for some other
  variants, but not for 0/1 knapsack, and not here.)

What IS safe, and is used, is the per-weight-count reduction: in any
feasible set at most floor(W / w) items of weight w can appear, because
each of them weighs w and the total weight is at most W.  So for each
weight w we only ever need the floor(W / w) most valuable items of that
weight; the rest can never be part of an optimal set.  This matters most
when W is tiny and n is huge (for example n = 20000, W = 60: it cuts the
item list from 20000 down to about 260 before the DP runs).

Other safe preprocessing, done for every case:

  * Items heavier than W can never be taken: drop them.
  * Items of value 0 never raise the answer: drop them (taking one can
    only consume capacity).  Items of weight 0 are free value: bank their
    value up front and drop them, because the DP below assumes weights
    are at least 1 (a weight-0 item would otherwise be counted many
    times by the capacity DP).  The statement promises weights >= 1, so
    this is only defensive.

Speed notes (the score is the smallest CPU time among entries that pass
everything, so every hot loop below is written to stay in C where it can):

  * The capacity DP and the value DP are both written as list
    comprehensions, not as Python-level per-cell loops.  A comprehension
    over a slice runs at C speed; a `for c in range(W, w-1, -1)` loop with
    a Python body is several times slower on the same cell count, and a
    `map(max, ...)` formulation measured slower than the comprehension
    too (benchmarked locally on the 250 x 4000 and 150 x 8000 shapes).
  * The value DP stores, for each value v, the *least* weight of a subset
    worth at least v (not exactly v).  That table is non-decreasing in v,
    so the answer is found with one binary search instead of a linear
    scan back down from the total value.  A linear scan would cost
    O(total value) Python steps on top of the DP itself.
  * Meet in the middle prunes each half's subset list after every item
    (keeping only the pairs no other pair beats), instead of enumerating
    all 2^(n/2) subsets and pruning once at the end.  On the n = 30 shape
    this measured about 200x faster (0.4 ms instead of 93 ms) with the
    same answer, because the pruned frontier stays tiny for random data.
    In the worst case (nothing prunes) it costs about the same as the
    enumerate-then-prune version, so there is no downside.
  * Only `bisect` is imported from the standard library, besides what
    main.py needs.  Nothing heavy is imported at all.
"""

# A case is solved by DP over capacities when n * W is at most this, and by
# DP over values when n * total_value is at most this.  The competition
# guarantees 2,000,000 for the bound a case relies on; the extra headroom
# only lets the dispatcher pick a DP when it is genuinely the cheapest of
# the three methods, never to take a DP a case does not need.
_DP_CELL_LIMIT = 3_000_000

# Meet in the middle is used for n up to this.  The guarantee only needs
# n <= 30; the few extra values are harmless (2**17 subsets a half) and let
# the dispatcher fall back to it for a case whose DP estimates both miss.
_MITM_N_LIMIT = 34

# The per-weight-count reduction (keep only the floor(W / w) best items of
# each weight) is only worth its grouping cost when the item count is much
# larger than the capacity; below that the DP is already cheap and the
# grouping would only add overhead.
_GROUP_REDUCTION_RATIO = 5


def solve_case(flat, n_items, capacity):
    """Solve one knapsack case exactly.

    `flat` is the case's items as a flat list of ints,
    [w0, v0, w1, v1, ...] (length 2 * n_items), and `capacity` is W.
    Returns the optimal total value as an int.
    """
    W = capacity

    # -- Step 1: filter to the usable items, and bank the free value. -----
    # An item is usable when its weight fits on its own (weight <= W) and
    # it is worth taking (value > 0).  Items of weight 0 are free value:
    # they are always taken, so add their value to the answer now and
    # keep them out of the DP, which assumes weights >= 1.
    weights = []
    values = []
    total_weight = 0
    total_value = 0
    free_value = 0
    append_w = weights.append
    append_v = values.append
    m = len(flat)
    for i in range(0, m, 2):
        w = flat[i]
        v = flat[i + 1]
        if v <= 0:
            # Worth nothing: taking it can only eat capacity, so it never
            # belongs to an optimal set.  (v == 0 items are common in the
            # small random tests; dropping them also shrinks the DP.)
            continue
        if w > W:
            # Heavier than the whole knapsack: never usable.
            continue
        if w == 0:
            # Defensive only (the statement promises weight >= 1): free
            # value, taken unconditionally.
            free_value += v
            continue
        append_w(w)
        append_v(v)
        total_weight += w
        total_value += v

    n = len(weights)
    if n == 0:
        # No usable item: the empty set, value 0, plus any free value.
        return free_value

    # -- Step 2: bound (4): everything fits. -------------------------------
    # If the usable items' total weight fits in the knapsack, taking all
    # of them is feasible and clearly optimal (every value is >= 0).
    # This is O(n) and answers the big "everything fits" tests outright,
    # including the 3 x 15000-item cases, without touching any DP.
    if total_weight <= W:
        return free_value + total_value

    # -- Step 3: per-weight-count reduction (only when it can pay off). ----
    # When n is much larger than W, most items of any one weight can never
    # be used together: at most floor(W / w) of them fit.  Keep only that
    # many best-valued items per weight.  See the module docstring for why
    # this is safe, and why the superficially similar "drop dominated
    # items" rule is not.  The reduction is skipped for ordinary cases,
    # where grouping would cost more than it saves.
    if n > _GROUP_REDUCTION_RATIO * W:
        weights, values, n, total_value = _reduce_by_weight(
            weights, values, W
        )

    items = list(zip(weights, values))

    # -- Step 4: dispatch on the cheapest exact method. --------------------
    # Cost is counted in DP cells (n * W, n * total value) or in subsets
    # (2**(n/2), times a constant for the tuple work).  The three costs
    # are compared on the same rough scale; the winner is the method the
    # case's own bound names, because the bounds are exactly the shapes
    # that make one method cheap.  Ties go to the DP over capacities,
    # then the DP over values, then meet in the middle -- the order the
    # methods are listed in, which is also the order of increasing
    # per-operation overhead.
    #
    # A method is only a candidate when its cost is inside the DP cell
    # limit (for the two DPs) or n is small enough (for meet in the
    # middle).  If no method qualifies, the Pareto frontier below answers
    # the case exactly anyway -- the guarantee says that cannot happen,
    # since every case meets one of the four bounds, but a solver that
    # crashes on an unexpected case scores zero, so the fallback stays.
    candidates = []
    cost_capacity = n * W
    if cost_capacity <= _DP_CELL_LIMIT:
        candidates.append((cost_capacity, 0, "capacity"))
    cost_value = n * total_value
    if cost_value <= _DP_CELL_LIMIT:
        candidates.append((cost_value, 1, "value"))
    # Meet in the middle enumerates about 2**(n/2) subsets per half; the
    # +4 (a factor of 16) prices the tuple building and sorting against
    # the cheaper per-cell work of a DP.
    if n <= _MITM_N_LIMIT:
        candidates.append((1 << (n // 2 + 4), 2, "mitm"))

    if candidates:
        _, _, method = min(candidates)
        if method == "capacity":
            return free_value + _dp_capacity(items, W)
        if method == "value":
            return free_value + _dp_value(items, total_value, W)
        return free_value + _meet_in_middle(items, W)
    return free_value + _pareto_frontier(items, W)


def _reduce_by_weight(weights, values, W):
    """Keep, per weight w, only the floor(W / w) most valuable items.

    Any feasible set holds at most floor(W / w) items of weight w, so an
    optimal set can be transformed into one using only the kept items: for
    each weight, swap the items the set uses for the best-valued ones of
    that weight (there are at least as many kept as used, and each swap
    keeps the weight and does not lower the value).  Returns the reduced
    (weights, values, n, total_value).
    """
    groups = {}
    for w, v in zip(weights, values):
        bucket = groups.get(w)
        if bucket is None:
            groups[w] = [v]
        else:
            bucket.append(v)
    new_weights = []
    new_values = []
    new_total_value = 0
    append_w = new_weights.append
    append_v = new_values.append
    for w, bucket in groups.items():
        keep = W // w
        if len(bucket) > keep:
            # Only the best `keep` values of this weight can ever be used
            # together; sort once (C speed) and cut the tail off.
            bucket.sort(reverse=True)
            bucket = bucket[:keep]
        for v in bucket:
            append_w(w)
            append_v(v)
            new_total_value += v
    return new_weights, new_values, len(new_weights), new_total_value


def _dp_capacity(items, W):
    """DP over capacities: dp[c] = best value with total weight <= c.

    One row, updated in place from the high end by slicing: for each item
    (w, v), every capacity c >= w can either skip the item (keep dp[c])
    or take it (dp[c - w] + v, read from the row before this item).  The
    slice `dp[:W + 1 - w]` is the old row's values for c - w, so the
    comprehension builds the "take it" candidates and the second
    comprehension keeps the better of skip/take per capacity.  Because the
    candidates are read from a slice taken before the assignment, each
    item is used at most once -- this is the 0/1 DP, not the unbounded
    one.  Cost is n * W cell updates, all in C-level comprehensions.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        # Candidates for capacities w..W if this item is taken: the old
        # row shifted by w, plus v.  dp[:W + 1 - w] has length W + 1 - w,
        # matching dp[w:] exactly, so zip pairs them up in order.
        take = [x + v for x in dp[:W + 1 - w]]
        dp[w:] = [a if a >= b else b for a, b in zip(dp[w:], take)]
    return dp[W]


def _dp_value(items, total_value, W):
    """DP over values, "at least" form: g[v] = least weight of a subset
    worth at least v.

    Storing the least weight for "at least v" instead of "exactly v" keeps
    the table non-decreasing in v: needing more value can never need less
    weight.  That monotonicity is what makes the answer cheap to read off:
    one binary search for the largest v with g[v] <= W, instead of a
    Python-level scan back down from the total value (which would cost
    O(total value) extra steps on the biggest value-DP cases).

    The update for one item (w, v) is, for every target value t:

      * t <= v: taking just this item is worth v >= t at weight w, so
        g[t] = min(g[t], w);
      * t > v:  either skip the item (g[t]) or take it on top of a subset
        worth at least t - v, which costs g[t - v] + w.

    Both halves are again slice comprehensions over the old row, so each
    item is used at most once.  Cost is n * total_value cell updates.
    """
    # INF must exceed any weight sum the DP can build: at most
    # 20000 items * 10**12 = 2 * 10**16, so 2**62 is far beyond it.
    INF = 1 << 62
    g = [INF] * (total_value + 1)
    g[0] = 0
    for w, v in items:
        # Targets v..total_value: take the item on top of a subset worth
        # at least (target - v).  g[:total_value + 1 - v] is the old row
        # for those lower targets, shifted into place by the slice.
        take = [x + w for x in g[:total_value + 1 - v]]
        g[v:] = [a if a <= b else b for a, b in zip(g[v:], take)]
        # Targets 0..v-1: the item alone already reaches them at weight
        # w, so no target there needs more than w.  This costs
        # sum(v) = total_value over the whole run, negligible next to
        # the n * total_value main loop.  (For v == 1 the only target
        # below v is 0, whose entry is already 0, so there is nothing
        # to update and the slice assignment is skipped.)
        if v > 1:
            g[:v] = [a if a <= w else w for a in g[:v]]
    # g is non-decreasing, so the largest value whose least weight fits
    # is one binary search away (bisect_right is C speed).
    return bisect_right(g, W) - 1


def _meet_in_middle(items, W):
    """Meet in the middle for n <= 34 (the guarantee needs n <= 30).

    Split the items in two halves.  For each half, build the list of
    (weight, value) pairs of its subsets, pruning after every item: a
    pair is dropped when another pair is at least as light and at least
    as valuable, because any completion of the dropped pair is matched or
    beaten by the same completion of the pair that dominates it.  The
    surviving pairs, sorted by weight, have strictly increasing values,
    so for a left-half pair the best right-half partner is the heaviest
    right pair that still fits, found by binary search.

    Pruning after every item (rather than enumerating all 2**(n/2)
    subsets and pruning once) keeps the working lists at frontier size,
    which is tiny for the random shapes in the tests; in the worst case,
    where nothing prunes, the cost is the same order as enumerating
    everything, so the pruning can only help.
    """
    half = len(items) // 2
    left = _subset_frontier(items[:half], W)
    right = _subset_frontier(items[half:], W)
    right_weights = [w for w, _ in right]
    right_values = [v for _, v in right]
    best = 0
    for w, v in left:
        # Heaviest right pair that fits in the remaining capacity; its
        # value is the best partner value because the frontier's values
        # rise with its weights.
        i = bisect_right(right_weights, W - w) - 1
        if i >= 0:
            total = v + right_values[i]
            if total > best:
                best = total
    return best


def _subset_frontier(part, W):
    """All non-dominated (weight, value) pairs of subsets of `part`.

    Built item by item: start from the empty subset, add each item to
    every pair kept so far (skipping the ones that would overflow W),
    then sort by weight and drop every pair whose value does not beat
    all lighter pairs' values.  The result is sorted by weight with
    strictly increasing values.
    """
    pairs = [(0, 0)]
    for w, v in part:
        pairs += [
            (pw + w, pv + v) for pw, pv in pairs if pw + w <= W
        ]
        pairs.sort()
        # Prune to the non-dominated pairs.  The sort orders by weight,
        # then by value, so within one weight the largest value comes
        # last -- and only that one may survive: any other pair of the
        # same weight is dominated by it (same weight, less value), so
        # keeping it could only bloat the frontier.  A surviving pair
        # must also beat every lighter pair's value, so the survivors
        # end up sorted by weight with strictly increasing values.
        # (An earlier version of this scan kept every value that beat
        # the running best, including non-maximal values of a weight;
        # the answers stayed right, because a dominated pair can never
        # lead to a better completion, but the frontier grew without
        # bound on inputs with many equal weights -- 20000 items at
        # W = 60 ran the list into hundreds of megabytes.  Only the
        # maximal value of each weight is ever needed.)
        kept = []
        best_value = -1
        append = kept.append
        last = len(pairs) - 1
        for idx in range(len(pairs)):
            pw, pv = pairs[idx]
            if pv > best_value and (
                idx == last or pairs[idx + 1][0] != pw
            ):
                best_value = pv
                append((pw, pv))
        pairs = kept
    return pairs


def _pareto_frontier(items, W):
    """Fallback exact solver: the non-dominated (weight, value) frontier,
    built item by item over all items (the same idea as
    `_subset_frontier`, but without splitting in half).

    Correct for any case, and fast while the frontier stays small; it is
    only the last resort here because the frontier can in principle grow
    to min(W, total value) + 1 pairs, which the three dispatched methods
    avoid.  The answer is the value of the heaviest frontier pair that
    fits, which is also the largest value because frontier values rise
    with weights.
    """
    frontier = _subset_frontier(items, W)
    weights = [w for w, _ in frontier]
    i = bisect_right(weights, W) - 1
    if i < 0:
        return 0
    return frontier[i][1]


def _default_paths():
    """Resolve <input>/<id>.in -> <output>/<id>.out for the grader run.

    The harness tells the process driver where the staging directories
    live through MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR (the process
    driver does not mount them at the literal paths); in a container
    (docker/k8s, including the server grader) those variables are
    exactly "/input" and "/output", so the literal paths are kept as
    the fallback when the variables are unset.

    The input directory holds exactly one file.  Its stem (the name
    without the final extension) becomes the output file's stem, with
    a .out suffix, in the output directory.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(os.listdir(in_dir))
    in_name = names[0]
    in_path = in_dir + "/" + in_name
    if "." in in_name:
        stem = in_name[: in_name.rindex(".")]
    else:
        stem = in_name
    out_path = out_dir + "/" + stem + ".out"
    return in_path, out_path


def _paths():
    """Input and output paths: argv override for local testing, else the
    grader contract.  The override exists so the solver can be exercised
    without mounting /input; the graded run always takes the default."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    return _default_paths()


def main():
    in_path, out_path = _paths()

    # Read the whole batch at once: one read, one split, one int
    # conversion pass, all in C.  Reading line by line, or converting
    # with a Python-level loop, would dominate the runtime on the big
    # batches (the 3 x 15000-item test is about 0.95 MB of numbers).
    with open(in_path, "rb") as handle:
        data = handle.read()
    nums = list(map(int, data.split()))

    # Walk the integer list with a single index.  Case k starts at p:
    # nums[p] is N, nums[p + 1] is W, then 2 * N integers of items.
    # The slice hands solve_case exactly that case's items, flat.
    t = nums[0]
    p = 1
    answers = []
    append = answers.append
    for _ in range(t):
        n_items = nums[p]
        capacity = nums[p + 1]
        p += 2
        flat = nums[p : p + 2 * n_items]
        p += 2 * n_items
        append(str(solve_case(flat, n_items, capacity)))

    # One write of the whole answer block: T lines, each the optimal
    # value for its case, in input order, LF-terminated (a trailing LF
    # after the last line is allowed, and the reference outputs have
    # one).  Deterministic: the same input always yields the same bytes.
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as handle:
        handle.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main()
