[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/HasanAsgap/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/HasanAsgap/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

`main.py` reads one snapshot of Roblox games from `/input/<id>.in` and
writes a ranked shortlist of at most ten eligible game ids (under 25,000
total visits) to `/output/<id>.out` — the games most likely to pass
100,000 visits within the 30 days after the snapshot.

## Method

For each eligible game the program computes robust features from its 14
daily visit counts and metadata: a winsorized log-linear trend (each daily
count is capped at three times the game's median daily count, so one huge
day cannot fake growth), the fitted level at the last day, last-3-day and
last-day levels, growth rates, favorites share, session length, age,
spike ratio and spike-decay signals (how far the last day sits below the
series maximum, and the last-days trend), and the whole platform's drift.
A logistic regression fitted on the contest's 12 public practice
snapshots turns the features into a breakout probability; games are ranked
by it.

Only games clearing a probability threshold are listed (at least three
when any game clears the gate), and brand-new launches are listed only in
weeks where the platform is drifting up. When no game looks like a
breakout, or the week drifts down, the answer is an empty list — on a
week where nothing breaks out, any pick scores zero and an empty list
scores full marks.

## Results on the public examples (kit checker)

12 of 13 cases pass: ex1 1.00, p02 0.47, p03 0.77, p04 0.62, p05 0.60,
p06 0.52, p07 0.64, p08 0.93, p09 0.86, p10–p12 1.00 (empty lists on the
no-breakout weeks). The only miss is p01 (0.30), a quiet week with two
breakouts. Total: **92 / 100 dev points**. Leave-one-case-out: 88/96,
11 of 12 cases at or above the 0.4 bar. Every run is deterministic
(byte-identical on repeat runs) and takes 0.06–0.18 seconds, far inside
the 2-second cap. Python 3.13, standard library only, no network.
