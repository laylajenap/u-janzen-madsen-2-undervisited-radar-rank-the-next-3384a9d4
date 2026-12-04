#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot of Roblox game records and writes a ranked shortlist
of at most 10 eligible game ids (total visits under 25000) expected to
pass 100000 visits within the 30 days after the snapshot.

Ranking signal, per eligible game:
  * level: log1p of the median of the last 7 daily visits (zeros count,
    so young games are not flattered by a short history);
  * trend: Theil-Sen slope of log(visits + 1) over active days, clipped
    to [-0.1, 0.4], only the positive part up to 0.3 counts;
  * staying power: favorites / visits ratio and average session minutes;
  * spike guard: games whose single best day exceeds 6x the median of
    their nonzero days are dropped (one-day spikes fade within days).

Pure standard library, fully deterministic, no network, no randomness.
"""

import glob
import json
import math
import os
import sys

MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
SPIKE_LIMIT = 6.0
SLOPE_MIN = -0.1
SLOPE_MAX = 0.4
SLOPE_CAP = 0.3
W_TREND = 15.0
W_FAV = 6.0
W_SESSION = 0.04
LAST_DAYS = 7

# List-length / drift policy, chosen by leave-one-week-out A/B testing
# on the 13 public examples (see build note). None means "off".
# LOCO-validated winner: gap 1.5 + drift gate 0.97 (LOCO 52 pts vs 36
# for the full-10 baseline; in-sample 76 pts, mean DCG 0.627).
GAP = 1.5           # keep only picks within GAP of the top score
DRIFT_GATE = 0.97   # answer [] when platform drift falls below this


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def theil_sen_slope(days):
    """Median pairwise slope of log(d + 1) over active days (d > 0)."""
    pts = [(i, math.log(d + 1.0)) for i, d in enumerate(days) if d > 0]
    if len(pts) < 2:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        xa, ya = pts[a]
        for b in range(a + 1, len(pts)):
            xb, yb = pts[b]
            slopes.append((yb - ya) / (xb - xa))
    s = median(slopes)
    if s < SLOPE_MIN:
        return SLOPE_MIN
    if s > SLOPE_MAX:
        return SLOPE_MAX
    return s


def platform_drift(games):
    """Total visits of established games, last 7 days / first 7 days.

    Established games are the ineligible ones (visits >= 25000). Returns
    None when the ratio cannot be computed (too few days / no volume).
    """
    num = 0
    den = 0
    for game in games:
        if (game.get("visits") or 0) < ELIGIBLE_VISITS:
            continue
        daily = game.get("daily_visits") or []
        if len(daily) < 2 * LAST_DAYS:
            continue
        num += sum(daily[-LAST_DAYS:])
        den += sum(daily[:LAST_DAYS])
    if den <= 0:
        return None
    return num / den


def game_score(game):
    """Score an eligible game, or None when it must be dropped."""
    daily = [int(d) for d in (game.get("daily_visits") or [])]
    last = daily[-LAST_DAYS:] if daily else []
    level = median(last)
    slope = theil_sen_slope(daily)
    visits = game.get("visits") or 0
    fav = game.get("favorites") or 0
    fav_ratio = (fav / visits) if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    nonzero = [d for d in daily if d > 0]
    spike = (max(nonzero) / median(nonzero)) if nonzero else 0.0
    if spike > SPIKE_LIMIT:
        return None
    trend = slope if slope > 0.0 else 0.0
    if trend > SLOPE_CAP:
        trend = SLOPE_CAP
    return math.log1p(level) + W_TREND * trend + W_FAV * fav_ratio \
        + W_SESSION * session


def rank_games(games, gap=GAP, drift_gate=DRIFT_GATE):
    """Return the ranked list of game ids for one snapshot."""
    if drift_gate is not None:
        drift = platform_drift(games)
        if drift is not None and drift < drift_gate:
            return []
    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_VISITS:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        s = game_score(game)
        if s is None:
            continue
        scored.append((s, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if gap is not None and scored:
        top = scored[0][0]
        scored = [t for t in scored if t[0] >= top - gap]
    return [gid for _, gid in scored[:MAX_PICKS]]


def load_snapshot():
    """Return (data, input_path, output_path)."""
    if len(sys.argv) >= 2:
        path = sys.argv[1]
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        out = sys.argv[2] if len(sys.argv) >= 3 else None
        return data, path, out
    ins = sorted(glob.glob("/input/*.in"))
    if ins:
        path = ins[0]
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data, path, None
    return json.load(sys.stdin), None, None


def main():
    data, in_path, out_path = load_snapshot()
    games = data.get("games") or []
    ranked = rank_games(games)
    payload = json.dumps({"ranked": ranked}, ensure_ascii=False) + "\n"
    if out_path:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
        return
    if in_path and in_path.startswith("/input/"):
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join("/output", stem + ".out")
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
        return
    sys.stdout.write(payload)


if __name__ == "__main__":
    main()
