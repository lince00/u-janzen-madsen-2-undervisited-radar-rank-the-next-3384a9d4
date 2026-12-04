# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` (program/v1,
$500 escrow, 15 paid places).

`main.py` (Python 3.13, standard library only) reads one snapshot JSON
from `/input/<id>.in` and writes a ranked shortlist of at most 10 eligible
game ids (under 25,000 visits) to `/output/<id>.out`, most likely to pass
100,000 visits within 30 days first. An empty list is written when no game
looks like a breakout — the only passing answer on a no-breakout week.

## Method

A logistic model fitted on the kit's 12 public practice snapshots scores
each eligible game. Features: recent daily-visit level (spike-cleaned),
log-linear growth slopes over the last 10 and 7 days, favorites share,
average session length, game age, the week's platform drift (median growth
slope of the established games, which cleanly separates viral / normal /
quiet / no-breakout weeks), number of nonzero days, the log ratio of visits
still needed to the recent level, fit quality, end momentum, and a
one-day-spike flag. The list length maximises the expected nDCG-like score
under the model, bounded by the inferred week kind.

## Practice results (kit checker, bar 0.4)

11 of 13 public examples pass; mean score 0.70. Per practice snapshot:
p01 0.00, p02 0.47, p03 0.47, p04 0.34, p05 0.75, p06 0.59, p07 0.62,
p08 1.00, p09 0.86, p10 1.00, p11 1.00, p12 1.00, ex1 1.00.
Leave-one-snapshot-out validation: 10/12 pass at 0.4, 11/12 at 0.2,
7/12 at 0.6 — far above the baselines (top-10 by recent visits: 1/13;
top-10 by total visits: 1/13; always empty: 3/13).

Deterministic: two runs write byte-identical output. Runtime ~0.1 s per
case, far inside the 2 s cap.
