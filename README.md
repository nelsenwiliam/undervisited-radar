# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/nelsenwiliam/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/nelsenwiliam/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500): an offline program that reads one snapshot of Roblox game records
and writes a ranked shortlist (at most 10) of the games under 25,000 total
visits most likely to pass 100,000 visits within the following 30 days.

## How it runs

```sh
python3 main.py            # grader mode: reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # local mode: explicit paths
```

Pure Python 3 standard library, deterministic (no randomness, no clock, no
network), ~80 ms per snapshot — far inside the 2 s cap.

## Method

The 12 public practice snapshots (with known outcomes) were used to fit and
validate a forecaster; leave-one-case-out score 8.18/13, full-fit 8.87/13
on the official checker at the 0.4 bar (11 of 13 public examples pass).

1. **Per-game features.** Each game's 14 daily visits are turned into
   robust signals: winsorized recent level (each day capped at 3x the
   median, so a single spike day cannot dominate), log-linear growth
   slopes over the whole window, the first half and the last days,
   spike ratio and tail position (a spike that fades is discounted),
   rise over baseline, favorites share, session length, age, gap to
   100k visits, and a decayed-growth projection of the next 30 days
   (growth continues for 7 / 15 more days, then flattens).
2. **Breakout probability.** A regularized logistic model (weights
   fitted on the practice snapshots, hard-coded in `main.py`) maps the
   features to P(breakout). The fitted weights confirm the brief's
   hints: staying power (favorites share, session length) and a still-
   rising tail matter; a fading spike and a falling last-days slope
   hurt; new launches with a few days of high volume are real lottery
   tickets (~25% of one-day launches above 500 visits/day broke out).
3. **Week calibration.** Week-level features (platform drift from the
   established games, median growth slope, count of strong growers)
   calibrate the whole week: a week that looks like a "nothing broke
   out" week (median slope below -0.012 and at most 4 strong growers)
   yields an empty list — the only answer that scores there — while a
   quiet week gets its expected breakout count floored at 2.5, so its
   few breakouts are still chased.

4. **List length.** The list length (0-10) maximises the exact expected
   checker score under the model's probabilities, using the
   Poisson-binomial distribution of the total breakout count. Short,
   precise lists win quiet weeks (2-4 breakouts: one correct top pick
   already scores ~0.47); full 10-pick lists win viral weeks
   (11-18 breakouts).

## Local verification

Against the kit's public examples with the official checker
(`node examples/reference/checker/pack/main.ts`):

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | example | 1.000 | pass |
| p01  | quiet | 0.000 | fail |
| p02  | quiet | 0.296 | fail |
| p03  | quiet | 0.765 | pass |
| p04  | normal | 0.433 | pass |
| p05  | normal | 0.553 | pass |
| p06  | normal | 0.540 | pass |
| p07  | viral | 0.572 | pass |
| p08  | viral | 0.931 | pass |
| p09  | viral | 0.775 | pass |
| p10  | none | 1.000 | pass |
| p11  | none | 1.000 | pass |
| p12  | none | 1.000 | pass |

Total 8.87 / 13. Two runs over all examples are byte-identical, and the
program runs cleanly as `python3 -P -s` under an unprivileged user.
The known weak spot is p01: its two breakouts are a declining 3-day
launch and a near-threshold steady game, both nearly indistinguishable
from fizzlers in the snapshot — irreducible noise in this simulation.

## Files

- `main.py` — the whole entry (features, fitted model, list choice).
- `README.md` — this file.
- `LICENSE` — MIT.
- `cron-prompt.txt` — the scheduled task text that started this build.

<sub>Entered on [make.fun](https://make.fun/?ref=jec6kmxh&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
