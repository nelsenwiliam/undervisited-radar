#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
``*.in`` file found in /input (or from argv[1] when given, for local runs)
and writes {"ranked": [...]} -- at most 10 eligible game ids, likeliest
first -- to /output/<id>.out (or argv[2] when given).

Method (fitted offline on the 12 public practice snapshots, whose outcomes
are known; leave-one-case-out score 8.18/13, full-fit 8.87/13):
  * per game, robust features of its 14 daily visits: winsorized recent
    level, log-linear growth slopes (whole window, first half, last days),
    spike detection (a one-day jump that fades), tail position, rise over
    baseline, favorites share, session length, age, gap to 100k visits,
    and a decayed-growth projection of the next 30 days;
  * a regularized logistic model turns the features into P(breakout);
  * week-level features (platform drift, median growth slope, count of
    strong growers) calibrate the week: a week that looks like a
    "nothing broke out" week (median slope <= -0.012 and few strong
    growers) yields an empty list, and a quiet week gets its expected
    breakout count floored so its few breakouts are still chased;
  * the list length (0..10) maximises the exact expected checker score
    under the model's probabilities, using the Poisson-binomial
    distribution of the total breakout count.

Pure standard library, deterministic (no randomness, no clock, no I/O
besides the snapshot), well inside the 2 s cap.
"""

import json
import math
import os
import statistics
import sys

# Rank weights of the checker score: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1); the score divides by the sum of the first
# max(#picks, #breakouts capped at 10) weights.
W = [1.0 / math.log2(i + 2) for i in range(10)]

# Logistic model fitted on the 12 public practice snapshots (68 breakouts
# among 2325 eligible games). Feature order is NAMES below.
NAMES = [
    "logL3w", "logL7w", "s_all", "s_last", "s_first", "spike", "tail",
    "rise", "fav", "sess", "logdays", "logneed", "actdays", "logL3",
    "upfrac", "drift_big", "drift_all", "med_ratio", "slope_p50",
    "slope_p90", "strong2", "log_proj7", "log_proj15", "r2", "s3",
    "l3_l7", "launch_vol", "is_new", "fav_slope", "sess_slope",
    "L3_need", "logvisits", "launch_total", "launch_days",
]
WEIGHTS = [
    0.3303646862901141, 0.21626487709436837, 0.17486821643013084,
    -0.39255144314560503, 0.2877092446359679, -0.39624300120273664,
    0.9244454231077077, 0.5050888390575055, 0.5014219800506904,
    0.2356475702490944, -0.15617795075418486, 0.04951117230972151,
    0.2936194118538433, 0.2501927822351352, -0.23770121687886417,
    -0.08524113942630313, -0.12362502098746676, 0.14036595207465014,
    0.2605793538731373, 0.2684585299843186, 0.4104911069352933,
    0.30388295119595626, 0.2985772711817385, -0.02843005173232459,
    -0.28101722914627364, 0.5420198315016505, 0.11855053196373798,
    0.07900688225301292, -0.07551802908020082, 0.07843339900061132,
    0.32110440423619613, 0.20475907346986233, -0.22398634293054845,
    -0.06375031054288222,
]
BIAS = -6.223029958379392
MEAN = [
    4.632167401296876, 4.525358024275109, 0.01029781905094464,
    0.006003489683271752, 0.003743562382408509, 1.1426636707562439,
    0.6773331513959756, 0.10686306633246417, 0.052467210006016916,
    13.898709677419369, 3.5727746340272803, 11.446982157075968,
    11.931612903225806, 4.712228743890272, 0.4546038215070472,
    1.0856614294305749, 1.2361409386922066, 1.1866286311916039,
    0.003162830157793298, 0.11113295520888455, 2.15389425300212,
    -3.301916474383427, -3.1481674675225984, 0.3929289691503438,
    0.004679151574772107, 0.10805415061437894, 0.28638852247502683,
    0.09548387096774194, 0.0006592460784802378, 0.018920247426126413,
    -6.814814755779079, 8.059431624644303, 0.6179192024058828,
    0.33505376344086024,
]
SCALE = [
    1.4671358757212531, 1.4210064735690133, 0.0931698720607615,
    0.14381671957985392, 0.0979324713736075, 0.6470061677959574,
    0.26952860714124977, 0.4814329321623381, 0.029846974926636672,
    7.748135707201991, 1.5817431155028097, 0.07147674885333805,
    4.0277599340967605, 1.5461124279882394, 0.1924032143270865,
    0.16071943620337678, 0.212167325302046, 0.21056114507570856,
    0.017708159718391858, 0.04628282722765356, 0.6304872625900942,
    1.700869193674119, 1.9626060922206638, 0.3370908979344418,
    0.17603847115857393, 0.3195533306069036, 1.200340721525218,
    0.29388212152623383, 0.00552154664078816, 0.1543451133960916,
    1.4984253699153178, 1.3163214084674832, 1.9353513645646372,
    0.9526404997902728,
]

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10
# Poisson-binomial truncation: counts above this carry negligible mass.
MAX_COUNT = 30

def _slope_log(values):
    """Slope of the least-squares line through log(v + 1) vs day index."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = range(n)
    ys = [math.log(v + 1) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _percentile(sorted_values, q):
    """Linear-interpolation percentile, as numpy's default method."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _active_days(daily):
    """Daily visits from the release day on (leading zeros are pre-release)."""
    first = 0
    while first < len(daily) and daily[first] == 0:
        first += 1
    return daily[first:]


def _winsorized(active):
    """Cap each day at 3x the median, so one spike day cannot dominate."""
    if not active:
        return []
    med = statistics.median(active)
    cap = 3 * med if med > 0 else 0
    if cap <= 0:
        return list(active)
    return [min(v, cap) for v in active]


def game_features(game):
    """The 28 per-game features, in NAMES order (positions 0-14, 21-33)."""
    daily = game["daily_visits"]
    act = _active_days(daily)
    win = _winsorized(act)
    visits = game["visits"]
    fav = game["favorites"] / max(1, visits)
    need = max(1, BREAKOUT_VISITS - visits)
    log_need = math.log(need)

    med = statistics.median(act) if act else 0
    l3 = sum(act[-3:]) / 3.0 if act else 0.0
    l3w = sum(win[-3:]) / 3.0 if win else 0.0
    l7w = sum(win[-7:]) / 7.0 if win else 0.0
    s_all = _slope_log(win)
    s_last = _slope_log(win[-4:]) if len(win) >= 4 else s_all
    s_first = _slope_log(win[:7]) if len(win) >= 7 else s_all
    spike = math.log1p(max(act) / max(1, med)) if act else 0.0
    tail = act[-1] / max(1, max(act)) if act else 0.0
    base = statistics.median(win[:-3]) if len(win) > 3 else l3w
    rise = math.log(max(0.1, l3w / max(1, base)))
    log_l3w = math.log1p(l3w)
    log_l3 = math.log1p(l3)
    upfrac = (
        sum(1 for i in range(1, len(win)) if win[i] > win[i - 1])
        / max(1, len(win) - 1)
    )

    # Decayed-growth projection of the next 30 days: daily visits keep
    # growing at the fitted rate for D more days, then stay flat.
    r = max(-0.05, min(s_all, 0.6))

    def projected(days_growing):
        total = 0.0
        for t in range(1, 31):
            total += l3w * math.exp(r * min(t, days_growing))
        return total

    log_proj7 = math.log(max(1.0, projected(7)) / need)
    log_proj15 = math.log(max(1.0, projected(15)) / need)

    # R^2 of the log-linear fit (how steady the growth is).
    if len(win) >= 3:
        ys = [math.log(v + 1) for v in win]
        n = len(ys)
        mx = (n - 1) / 2.0
        my = sum(ys) / n
        ss_tot = sum((y - my) ** 2 for y in ys)
        a = my - s_all * mx
        ss_res = sum((y - (a + s_all * x)) ** 2 for x, y in enumerate(ys))
        r2 = 1.0 - ss_res / max(1e-9, ss_tot)
    else:
        r2 = 0.0
    s3 = _slope_log(win[-3:]) if len(win) >= 3 else s_all
    l3_l7 = (
        math.log(max(1e-9, (sum(win[-3:]) / 3.0) / max(1, sum(win[-7:]) / 7.0)))
        if win
        else 0.0
    )
    actdays = len(act)
    log_visits = math.log(max(1, visits))
    return {
        "logL3w": log_l3w,
        "logL7w": math.log1p(l7w),
        "s_all": s_all,
        "s_last": s_last,
        "s_first": s_first,
        "spike": spike,
        "tail": tail,
        "rise": rise,
        "fav": fav,
        "sess": game["avg_session_min"],
        "logdays": math.log(game["days_since_release"]),
        "logneed": log_need,
        "actdays": float(actdays),
        "logL3": log_l3,
        "upfrac": upfrac,
        "log_proj7": log_proj7,
        "log_proj15": log_proj15,
        "r2": r2,
        "s3": s3,
        "l3_l7": l3_l7,
        "launch_vol": log_l3 if actdays <= 2 else 0.0,
        "is_new": 1.0 if actdays <= 3 else 0.0,
        "fav_slope": fav * s_all,
        "sess_slope": game["avg_session_min"] * s_all / 10.0,
        "L3_need": log_l3w - log_need,
        "logvisits": log_visits,
        "launch_total": log_visits if actdays <= 3 else 0.0,
        "launch_days": float(actdays) if actdays <= 4 else 0.0,
    }


def week_features(games):
    """Week-level features, shared by every game in the snapshot."""
    big = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]

    def total(gs, a, b):
        return sum(sum(g["daily_visits"][a:b]) for g in gs)

    n = len(games[0]["daily_visits"]) if games else 14
    h = n // 2
    drift_big = total(big, h, n) / max(1, total(big, 0, h))
    drift_all = total(games, h, n) / max(1, total(games, 0, h))
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    ratios = []
    slopes = []
    strong = 0
    for g in eligible:
        d = g["daily_visits"]
        hh = len(d) // 2
        ratios.append(sum(d[hh:]) / max(1, sum(d[:hh])))
        act = _active_days(d)
        s = _slope_log(_winsorized(act))
        slopes.append(s)
        if s > 0.1 and sum(act[-3:]) / 3.0 > 500:
            strong += 1
    slopes_sorted = sorted(slopes)
    return {
        "drift_big": drift_big,
        "drift_all": drift_all,
        "med_ratio": statistics.median(ratios) if ratios else 1.0,
        "slope_p50": statistics.median(slopes) if slopes else 0.0,
        "slope_p90": _percentile(slopes_sorted, 0.9),
        "strong2": math.log1p(strong),
    }

def breakout_probability(features, week):
    """P(breakout) from the fitted logistic model."""
    z = BIAS
    for name, weight, mean, scale in zip(NAMES, WEIGHTS, MEAN, SCALE):
        x = features.get(name, week.get(name, 0.0))
        z += weight * (x - mean) / scale
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _b_dist(probs):
    """Poisson-binomial distribution of the breakout count, truncated."""
    dp = [0.0] * (MAX_COUNT + 1)
    dp[0] = 1.0
    for pi in probs:
        upper = min(MAX_COUNT, len(probs))
        for j in range(upper, 0, -1):
            dp[j] = dp[j] * (1.0 - pi) + dp[j - 1] * pi
        dp[0] *= 1.0 - pi
    total = sum(dp)
    if total > 0:
        dp = [v / total for v in dp]
    return dp


def _expected_score(order, probs, k, dists_wo):
    """Exact E[checker score] of the first k ranked picks under the model.

    dists_wo[j] is the breakout-count distribution with pick j removed.
    """
    if k == 0:
        return 0.0
    wc = [0.0]
    for w in W:
        wc.append(wc[-1] + w)
    total = 0.0
    for j in range(k):
        idx = order[j]
        dp = dists_wo[j]
        s = 0.0
        for b in range(1, len(dp)):
            den = wc[max(k, min(b, MAX_PICKS))]
            if den > 0:
                s += dp[b - 1] / den
        total += W[j] * probs[idx] * s
    return total


def rank_games(games):
    """Return the ranked list of eligible game ids (at most 10)."""
    week = week_features(games)
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not eligible:
        return []

    probs = []
    for g in eligible:
        feats = game_features(g)
        probs.append(breakout_probability(feats, week))

    # Week calibration. A week whose platform is flat-to-falling and that
    # holds almost no strong growers is most likely a week where nothing
    # broke out: then an empty list is the only way to score. Otherwise
    # a quiet week still holds 2-4 breakouts, so the model's expected
    # count is floored at 2.5 (it undercounts quiet weeks).
    strong_count = math.expm1(week["strong2"])
    slope_p50 = week["slope_p50"]
    if slope_p50 < -0.012 and strong_count <= 4:
        p_none = 0.85
    elif slope_p50 < -0.010 or strong_count <= 4:
        p_none = 0.45
    else:
        p_none = 0.05

    total_p = sum(probs)
    scale = 1.0
    if total_p < 2.5:
        scale = min(3.0, 2.5 / max(total_p, 1e-9))
    adj = [min(max(p * scale, 0.0), 0.9) for p in probs]

    order = sorted(range(len(eligible)), key=lambda i: (-adj[i], eligible[i]["id"]))
    top = order[:15]
    dists_wo = {}
    for rank_pos, idx in enumerate(top):
        rest = adj[:idx] + adj[idx + 1:]
        dists_wo[rank_pos] = _b_dist(rest)

    best_k = 0
    best_e = p_none
    for k in range(1, MAX_PICKS + 1):
        if k > len(order):
            break
        e = (1.0 - p_none) * _expected_score(order, adj, k, dists_wo)
        if e > best_e:
            best_e = e
            best_k = k
    return [eligible[i]["id"] for i in order[:best_k]]


def _find_case():
    """Locate the snapshot: argv paths, else the single file in /input."""
    if len(sys.argv) >= 2:
        in_path = sys.argv[1]
        if len(sys.argv) >= 3:
            out_path = sys.argv[2]
        else:
            stem = os.path.splitext(os.path.basename(in_path))[0]
            out_path = os.path.join(os.path.dirname(in_path), stem + ".out")
        return in_path, out_path
    in_dir = "/input"
    names = sorted(
        name for name in os.listdir(in_dir) if name.endswith(".in")
    ) if os.path.isdir(in_dir) else []
    if not names:
        raise SystemExit("no .in file found in /input")
    case_id = names[0][:-3]
    return (
        os.path.join(in_dir, names[0]),
        os.path.join("/output", case_id + ".out"),
    )


def main():
    in_path, out_path = _find_case()
    with open(in_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    games = snapshot.get("games", [])
    ranked = rank_games(games)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
