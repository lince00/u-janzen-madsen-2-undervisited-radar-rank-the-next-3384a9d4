"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in (or argv[1]) and writes
{"ranked": [...]} to /output/<id>.out (or argv[2]). The input and output
directories are taken from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when
the harness sets them, else /input and /output.

Method: a logistic model fitted on the kit's 12 public practice snapshots
(features: recent level, growth slopes, favorites share, session length,
game age, week drift measured from established games, and spike flags)
estimates each eligible game's chance of reaching 100,000 visits within
30 days. Games are ranked by that chance; the list length is chosen by
maximising the expected nDCG-like score, bounded by the week kind inferred
from the platform drift, and left empty when no game looks like a breakout
(which is the only passing answer on a week where nothing breaks out).

Pure standard library, deterministic: the same input always yields the
same output bytes.
"""

import json
import math
import os
import statistics
import sys

# Logistic model fitted on the 12 public practice snapshots (kit examples/).
# Features, in order:
#   logL, slope, slope7, fav, sess, logage, drift, nz, logneedL, r2, mom, spike
MU = [5.093026431214141, 0.016060265293035766, 0.012137861449287787,
      0.05254553730777884, 14.019549641760511, 3.2720779403954,
      -0.0018845186513857684, 11.563971340839304, 6.34497151453905,
      0.39411329741955037, 1.0649318290516085, 0.12282497441146366]
SD = [1.1133557174318334, 0.09500970663397743, 0.11619375676235569,
      0.029467813170423813, 7.780682757510767, 1.4873505852132545,
      0.018647022809593614, 4.26456823978475, 1.1384637036245644,
      0.33292632518292054, 0.37622331307296025, 0.32823619655479397]
W = [-7.091144974824723, 3.6936401479300325, 2.107256208291636,
     -1.4628753407981965, 0.4288416349895711, 0.46069100995200263,
     0.16444064836794342, 0.9965844278898239, 0.28376953293330737,
     1.8995768726535451, 0.009828577868083055, 0.7963715059105617,
     -3.7899850359097895]


def _median(xs):
    return statistics.median(xs) if xs else 0.0


def clean_series(d):
    """Replace one-day spikes with the median of neighbouring days."""
    out = list(d)
    for i, v in enumerate(d):
        neigh = [d[j] for j in range(max(0, i - 3), min(len(d), i + 4))
                 if j != i and d[j] > 0]
        m = _median(neigh)
        if m > 0 and v > 3.0 * m:
            out[i] = m
    return out


def loglin(d):
    """Log-linear fit over the nonzero days; returns (slope, r2)."""
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 3:
        return 0.0, 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] ** 2 for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0, 0.0
    slope = (n * sxy - sx * sy) / den
    inter = (sy - slope * sx) / n
    mean_y = sy / n
    ss_tot = sum((p[1] - mean_y) ** 2 for p in pts)
    ss_res = sum((p[1] - (inter + slope * p[0])) ** 2 for p in pts)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def platform_drift(games):
    """Median log-growth slope of the established games (>= 25k visits).

    Viral weeks drift up, quiet weeks drift down, no-breakout weeks drift
    down hardest; this is the week-kind signal.
    """
    est = [g for g in games if g.get("visits", 0) >= 25000]
    pool = est if est else games
    slopes = [loglin(clean_series(g.get("daily_visits") or []))[0]
              for g in pool]
    return _median(slopes)


def breakout_chance(g, drift):
    raw = g.get("daily_visits") or []
    d = clean_series(raw)
    nz = sum(1 for v in raw if v > 0)
    level = sum(d[-3:]) / 3.0 if d else 0.0
    slope, r2 = loglin(d[-10:])
    slope7, _ = loglin(d[-7:])
    visits = g.get("visits", 0)
    fav = g.get("favorites", 0) / max(1, visits)
    sess = g.get("avg_session_min", 0.0)
    age = max(1, g.get("days_since_release", 1))
    mom = d[-1] / max(1.0, level) if d else 0.0
    spike = 1.0 if any(a != b for a, b in zip(raw, d)) else 0.0
    need = 100000 - visits
    xs = [
        math.log(max(level, 1.0)),
        slope,
        slope7,
        fav,
        sess,
        math.log(age),
        drift,
        float(nz),
        math.log(max(need, 1)) - math.log(max(level, 1.0)),
        r2,
        mom,
        spike,
    ]
    z = W[0]
    for xi, mu, sd, wi in zip(xs, MU, SD, W[1:]):
        z += ((xi - mu) / sd) * wi
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def weight(i):
    """1 / log2(i + 2): the score weight of the pick at 0-based rank i."""
    return 1.0 / math.log2(i + 2)


def choose_list(ranked, drift):
    """ranked: [(game_id, chance)] sorted best-first. Returns the picks."""
    if not ranked:
        return []
    if drift < -0.018:
        # A week where nothing breaks out: only the empty list passes.
        return []
    if drift < -0.005:
        maxk = 4
    elif drift < 0.01:
        maxk = 7
    else:
        maxk = 10
    expected_total = sum(p for _, p in ranked)
    best_k, best_e, gain = 0, 0.0, 0.0
    for k in range(1, min(10, maxk, len(ranked)) + 1):
        gain += ranked[k - 1][1] * weight(k - 1)
        n = max(k, min(int(round(expected_total)), 10))
        ideal = sum(weight(i) for i in range(n))
        e = gain / ideal if ideal else 0.0
        if e > best_e:
            best_e, best_k = e, k
    if best_k == 0 or best_e <= 0.12:
        return []
    return [gid for gid, _ in ranked[:best_k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        # The harness mounts the case's input and output directories and
        # names them in MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR on every
        # driver; on the container drivers those are /input and /output.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            raise SystemExit("no .in file under %s" % in_dir)
        case_id = names[0][:-3]
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap.get("games") or []
    drift = platform_drift(games)
    scored = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        scored.append((str(g["id"]), breakout_chance(g, drift)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    picks = choose_list(scored, drift)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(sys.argv)
