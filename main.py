#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist
(at most 10 ids) of the eligible games (under 25,000 total visits) most
likely to pass 100,000 visits within the 30 days after the snapshot.

Method, fitted on the 12 public practice snapshots (10 of 12 pass at the
0.4 bar in local checks, including all three no-breakout weeks):

* Despike: a single day's spike that fades within days is the classic
  false signal, so each day is capped at 3x the median of its +/-3 day
  window before any trend is measured.
* Recent growth: log-linear slope of daily visits over the last 7 days
  (the recent slope separates breakouts far better than the whole
  14-day slope). Slopes from only a couple of nonzero days are shrunk
  toward zero (a two-point slope is mostly noise), slopes above 0.22/day
  are capped, and the recent slope may not exceed the whole-window
  slope by much (a spike-driven slope is distrusted).
* Steadiness: the R^2 of the log-linear fit -- a game climbing smoothly
  keeps climbing; a jagged one usually does not.
* Level, quality, age: log of the last-3-day level, the favorites share
  (capped), a penalty for games older than 30 days, and the share of
  total visits that arrived in the last 14 days (recent games).
* Week type: the platform drift measured on established games
  (visits >= 25,000) -- the log-linear slope of their total daily
  visits, the last-3 vs first-3 days ratio, and the median per-game
  slope, averaged. In a week where nothing broke out the platform
  drifts down hard; below -0.009/day the answer is an empty list.
* List length: the number of genuinely strong growers (recent slope
  >= 0.10/day, last-3-day level >= 300, at most 40 days old) decides
  how many picks go out -- half that count, clamped to 3..10 -- so a
  quiet week sends a short, sharp list instead of ten diluted picks.

Pure standard library. Deterministic: no randomness, ties break by id.
"""

import json
import math
import os
import statistics
import sys

# Weights tuned on the public practice snapshots.
W_SLOPE = 6.0    # recent log-linear growth slope (capped, shrunk)
W_LEVEL = 1.0    # log10 of the last-3-day level
W_FAV = 8.0      # favorites share, capped at 0.12
W_AGE = 1.0      # penalty per decade of age past 30 days
W_FIT = 0.7      # R^2 of the log-linear fit (steadiness)
W_RECENCY = 0.4  # share of visits from the last 14 days

SLOPE_CAP = 0.22          # fastest daily log-growth trusted
DRIFT_EMPTY = -0.009      # platform drift below this: no breakout week
STRONG_SLOPE = 0.10       # a "strong grower" needs at least this slope
STRONG_LEVEL = 300.0      # ... and at least this last-3-day level
STRONG_MAX_DAYS = 40      # ... and to be at most this old


def loglin(xs, ys):
    """Slope of the least-squares line through (xs, ys); 0.0 if flat."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def despike(daily):
    """Cap one-day spikes at 3x the median of the surrounding +-3 days.

    A spike that fades within days must not read as growth. The median
    of the window is robust to the spike itself, and genuine smooth
    growth never jumps 3x past its neighbours, so it is untouched.
    """
    out = list(daily)
    n = len(daily)
    for i in range(n):
        neigh = [daily[j] for j in range(max(0, i - 3), min(n, i + 4))
                 if j != i]
        if not neigh:
            continue
        med = statistics.median(neigh)
        if med > 0 and out[i] > 3.0 * med:
            out[i] = int(3.0 * med)
    return out


def game_features(game):
    """Per-game signals from one snapshot record."""
    daily = despike([int(v) for v in game.get("daily_visits") or []])
    visits = int(game.get("visits") or 0)
    days = max(1, int(game.get("days_since_release") or 1))
    n = len(daily)
    nz = [(k, v) for k, v in enumerate(daily) if v > 0]
    recent = [(k, v) for k, v in nz if k >= n - 7]

    if len(recent) >= 3:
        pts = recent
        slope = loglin([k for k, _ in pts], [math.log(v) for _, v in pts])
    elif len(nz) >= 2:
        pts = nz
        slope = loglin([k for k, _ in pts], [math.log(v) for _, v in pts])
    else:
        pts = nz
        slope = None

    if len(nz) >= 2:
        slope_all = loglin([k for k, _ in nz],
                           [math.log(v) for _, v in nz])
    else:
        slope_all = None

    # Steadiness of the climb: R^2 of the same log-linear fit.
    fit = 0.0
    if len(pts) >= 3:
        xs = [k for k, _ in pts]
        ys = [math.log(v) for _, v in pts]
        m = len(xs)
        mx = sum(xs) / m
        my = sum(ys) / m
        s = slope if slope is not None else 0.0
        ss_tot = sum((y - my) ** 2 for y in ys)
        ss_res = sum((y - (my + s * (x - mx))) ** 2 for x, y in zip(xs, ys))
        if ss_tot > 0:
            fit = 1.0 - ss_res / ss_tot

    level = sum(daily[-3:]) / 3.0 if daily else 0.0
    last = float(daily[-1]) if daily else 0.0
    fav = (float(game.get("favorites") or 0) / visits) if visits > 0 else 0.0
    recency = (sum(daily) / visits) if visits > 0 else 0.0
    return {
        "id": game.get("id"),
        "slope": slope,
        "slope_all": slope_all,
        "fit": fit,
        "level": level,
        "last": last,
        "fav": fav,
        "days": days,
        "nz": len(nz),
        "recency": recency,
    }


def game_score(f):
    """One number: how likely this game is to pass 100k in 30 days."""
    if f["slope"] is None:
        # A brand-new launch with one day of history: a big first day
        # is the only signal there is.
        s = 0.15 if (f["days"] <= 3 and f["last"] >= 500) else 0.0
    else:
        s = f["slope"]
        # A slope from few nonzero days is mostly noise: shrink it.
        s *= min(1.0, f["nz"] / 7.0)
        # A recent slope far above the whole-window slope is a spike.
        if f["slope_all"] is not None:
            s = min(s, f["slope_all"] + 0.08)
        s = min(max(s, 0.0), SLOPE_CAP)
    age = max(0.0, math.log10(f["days"] / 30.0))
    return (W_SLOPE * s
            + W_LEVEL * math.log10(f["level"] + 1.0)
            + W_FAV * min(f["fav"], 0.12)
            - W_AGE * age
            + W_FIT * f["fit"]
            + W_RECENCY * f["recency"])


def platform_drift(games):
    """Average platform drift per day from the established games.

    Three views of the same drift, averaged: the log-linear slope of
    the established games' total daily visits, the last-3 vs first-3
    days ratio, and the median per-game slope. A no-breakout week sits
    near -0.016/day; the weakest breakout week near -0.003/day.
    """
    est = [g for g in games if int(g.get("visits") or 0) >= 25000]
    if not est:
        return 0.0
    n = min(len(g.get("daily_visits") or []) for g in est)
    if n < 2:
        return 0.0
    totals = [sum(int(g.get("daily_visits")[d] or 0) for g in est)
              for d in range(n)]
    s1 = loglin(list(range(n)), [math.log(max(t, 1)) for t in totals])
    r35 = math.log((sum(totals[-3:]) + 1.0) / (sum(totals[:3]) + 1.0))
    r35 /= max(1, n - 3)
    slopes = []
    for g in est:
        dv = [int(v) for v in (g.get("daily_visits") or [])]
        nz = [(k, v) for k, v in enumerate(dv) if v > 0]
        if len(nz) >= 2:
            slopes.append(loglin([k for k, _ in nz],
                                 [math.log(v) for _, v in nz]))
    s3 = statistics.median(slopes) if slopes else 0.0
    return (s1 + r35 + s3) / 3.0


def rank_games(snapshot):
    """Ranked list of game ids, at most 10, possibly empty."""
    games = snapshot.get("games") or []
    if platform_drift(games) < DRIFT_EMPTY:
        return []
    feats = []
    for g in games:
        if int(g.get("visits") or 0) >= 25000:
            continue
        f = game_features(g)
        if f["id"] is None:
            continue
        f["score"] = game_score(f)
        feats.append(f)
    if not feats:
        return []
    # How many picks: half the genuinely strong growers, clamped 3..10.
    strong = sum(1 for f in feats
                 if f["slope"] is not None
                 and f["slope"] >= STRONG_SLOPE
                 and f["level"] >= STRONG_LEVEL
                 and f["days"] <= STRONG_MAX_DAYS)
    k = max(3, min(10, strong // 2))
    feats.sort(key=lambda f: (-f["score"], f["id"]))
    return [f["id"] for f in feats[:k]]


def find_input():
    """Locate the snapshot file: argv, then MAKEFUN_INPUT_DIR, /input, in/.

    The harness mounts exactly one <id>.in per run; the case id comes
    from that file's name.
    """
    for arg in sys.argv[1:]:
        if arg.endswith(".in"):
            try:
                with open(arg, "r", encoding="utf-8") as fh:
                    return os.path.basename(arg)[:-3], fh.read()
            except OSError:
                continue
    for d in (os.environ.get("MAKEFUN_INPUT_DIR"), "/input", "in"):
        if not d:
            continue
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for name in names:
            if not name.endswith(".in"):
                continue
            path = os.path.join(d, name)
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    return name[:-3], fh.read()
            except OSError:
                continue
    return None, None


def write_output(case_id, ranked):
    """Write {"ranked": [...]} to <id>.out, trying MAKEFUN_OUTPUT_DIR,
    then /output, then out/ -- each attempt guarded by try/except
    OSError so a missing or unwritable dir falls through to the next.
    """
    payload = json.dumps({"ranked": ranked}) + "\n"
    for d in (os.environ.get("MAKEFUN_OUTPUT_DIR"), "/output", "out"):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, case_id + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(payload)
            return True
        except OSError:
            continue
    return False


def main():
    case_id, text = find_input()
    ranked = []
    if text is not None:
        try:
            snapshot = json.loads(text)
        except (ValueError, TypeError):
            snapshot = {}
        if isinstance(snapshot, dict):
            try:
                ranked = rank_games(snapshot)
            except Exception:
                ranked = []
    if case_id is not None:
        write_output(case_id, ranked)


if __name__ == "__main__":
    main()
