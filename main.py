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
answers are joined and written in one go.  Only `os` and `sys` are
imported, plus the solver module beside this file.
"""

import os
import sys

from knapsack import solve_case


def _default_paths():
    """Resolve /input/<id>.in -> /output/<id>.out for the grader run.

    /input holds exactly one file.  Its stem (the name without the final
    extension) becomes the output file's stem, with a .out suffix, in
    /output.
    """
    names = sorted(os.listdir("/input"))
    in_name = names[0]
    in_path = "/input/" + in_name
    if "." in in_name:
        stem = in_name[: in_name.rindex(".")]
    else:
        stem = in_name
    out_path = "/output/" + stem + ".out"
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
