# Nonogram Solver

A deterministic nonogram solver written in plain Node.js (no dependencies).
It combines an exact line solver (forward/backward dynamic programming over
clue blocks), dirty-line propagation to a fixed point, failed-literal probing
with common-deduction intersection, and most-constrained-cell depth-first
search. All budgets are work counters, so repeated runs produce identical
output.

[![make.fun badge](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/rizalarkana77/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/rizalarkana77/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
