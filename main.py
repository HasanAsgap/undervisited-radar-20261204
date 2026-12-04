"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked shortlist
of at most ten eligible game ids (under 25,000 total visits) to
/output/<id>.out. A game is picked when the forecaster expects it to pass
100,000 visits within the 30 days after the snapshot.

How it forecasts: for every eligible game it builds robust features from
its 14 daily visit counts and its metadata. One-day spikes are tamed by
capping each daily count at three times the game's median daily count
before any trend is fitted, so a single huge day cannot fake growth. A
logistic regression fitted on the contest's 12 public practice snapshots
turns the features into a breakout probability, and games are ranked by
it. Brand-new launches only make the list in weeks where the whole
platform is drifting up, and when no game looks like a breakout (or the
week is drifting down) the answer is an empty list: on a week where
nothing breaks out any pick scores zero and an empty list scores full
marks.

Pure standard library, no network, no randomness: the output is a pure
function of the input, so repeated runs are byte-identical.
"""

import json
import math
import os
import sys

# Logistic-regression parameters, fitted on the contest's 12 public
# practice snapshots (leave-one-case-out: 88/96 dev points, 11 of 12
# cases at or above the 0.4 bar). Features are standardized with the
# means and standard deviations below before the weights apply.
FEATURES = [
    "log_level", "rate", "rate7", "log_last3", "log_lastday",
    "log_visits", "log_fav", "sess", "log_age", "nz", "young",
    "log_spike", "mono", "growth", "drift", "rate_x_nz",
    "young_x_drift", "young_x_lastday", "decay", "tail_slope",
]
WEIGHTS = [
    0.952209, 0.193726, 0.002884, 0.133159, 0.622562,
    0.396889, 0.67654, 0.246244, -0.334066, -0.135905,
    0.032154, -0.358222, -0.148263, -0.502214, 0.388393,
    1.260121, 0.413087, -0.044449, -0.875717, -0.254186,
]
INTERCEPT = -6.428988
MEANS = {
    "log_level": 4.633919, "rate": 0.012631, "rate7": 0.01999,
    "log_last3": 4.681772, "log_lastday": 4.696691,
    "log_visits": 8.059432, "log_fav": -2.989456, "sess": 1.389871,
    "log_age": 3.572775, "nz": 0.852258, "young": 0.127312,
    "log_spike": 0.648472, "mono": 0.455682, "growth": 1.082297,
    "drift": 1.236141, "rate_x_nz": 0.01127,
    "young_x_drift": 0.155513, "young_x_lastday": 0.738812,
    "decay": 0.525684, "tail_slope": 0.00264,
}
SDS = {
    "log_level": 1.538804, "rate": 0.084246, "rate7": 0.117086,
    "log_last3": 1.589163, "log_lastday": 1.614792,
    "log_visits": 1.316321, "log_fav": 0.526292, "sess": 0.774814,
    "log_age": 1.581743, "nz": 0.287697, "young": 0.333322,
    "log_spike": 0.798512, "mono": 0.193915, "growth": 1.930075,
    "drift": 0.212167, "rate_x_nz": 0.063258,
    "young_x_drift": 0.413539, "young_x_lastday": 1.969327,
    "decay": 0.628855, "tail_slope": 0.176314,
}

# Decision rule (tuned on the practice snapshots).
PICK_THRESH = 0.20   # list only games at least this likely to break out
GATE = 0.20          # best game must clear this, else answer empty
DRIFT_FLOOR = 1.07   # platform drift must clear this, else answer empty
MIN_PICKS = 3        # when the gate passes, list at least this many
YOUNG_DRIFT = 1.2    # brand-new launches need a week drifting this much

ELIGIBLE_MAX_VISITS = 25000
MAX_PICKS = 10


def _median(values):
    ordered = sorted(values)
    m = len(ordered)
    if m == 0:
        return 0
    if m % 2:
        return ordered[m // 2]
    return (ordered[m // 2 - 1] + ordered[m // 2]) / 2.0


def _log_slope(points):
    """Slope of a log-linear least-squares fit over (day, value) points."""
    if len(points) < 2:
        return 0.0
    xs = [p[0] for p in points]
    ys = [math.log(p[1]) for p in points]
    n = len(xs)
    xm = sum(xs) / n
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def game_features(game, drift):
    """Robust per-game features, exactly as the model was fitted on."""
    daily = game["daily_visits"]
    n = len(daily)
    pts = [(i, v) for i, v in enumerate(daily) if v > 0]
    vals = [v for _, v in pts]
    med = _median(vals)
    cap = 3.0 * med if med else 0
    capped = [(i, min(v, cap)) for i, v in pts]
    if len(capped) >= 2:
        b = _log_slope(capped)
        xs = [p[0] for p in capped]
        ys = [math.log(p[1]) for p in capped]
        xm = sum(xs) / len(xs)
        ym = sum(ys) / len(ys)
        level = math.exp(ym + b * ((n - 1) - xm))
    else:
        b = 0.0
        level = vals[-1] if vals else 0
    nz = len(pts)
    last3 = sum(daily[-3:]) / 3.0
    last7 = sum(daily[-7:]) / 7.0
    first7 = sum(daily[:7]) / 7.0
    tail7 = [(i, v) for i, v in enumerate(daily[-7:], start=n - 7) if v > 0]
    b7 = _log_slope(tail7)
    mono = 0
    for i in range(1, n):
        if daily[i] > daily[i - 1] and daily[i] > 0 and daily[i - 1] > 0:
            mono += 1
    mono = mono / max(nz - 1, 1)
    young = 1.0 if nz <= 4 else 0.0
    mx = max(daily) if daily else 0
    last = daily[-1] if daily else 0
    decay = math.log(mx / max(last, 1))
    tail4 = [(i, v) for i, v in enumerate(daily[-4:], start=n - 4) if v > 0]
    tail_slope = _log_slope(tail4)
    rate = _clamp(b, -0.15, 0.35)
    return {
        "log_level": math.log(max(level, 1)),
        "rate": rate,
        "rate7": _clamp(b7, -0.15, 0.35),
        "log_last3": math.log(max(last3, 1)),
        "log_lastday": math.log(max(last, 1)),
        "log_visits": math.log(max(game["visits"], 1)),
        "log_fav": math.log(game["favorites"] / max(game["visits"], 1) + 0.005),
        "sess": game["avg_session_min"] / 10.0,
        "log_age": math.log(game["days_since_release"]),
        "nz": nz / 14.0,
        "young": young,
        "log_spike": math.log(mx / max(med, 1)),
        "mono": mono,
        "growth": math.log(max(last7, 1)) - math.log(max(first7, 1)),
        "drift": drift,
        "rate_x_nz": rate * (nz / 14.0),
        "young_x_drift": young * drift,
        "young_x_lastday": young * math.log(max(last, 1)),
        "decay": decay,
        "tail_slope": _clamp(tail_slope, -0.5, 0.5),
    }


def breakout_probability(feats):
    z = INTERCEPT
    for name, w in zip(FEATURES, WEIGHTS):
        z += w * (feats[name] - MEANS[name]) / SDS[name]
    z = _clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    if not games:
        return []
    usable = [g for g in games if g.get("daily_visits")]
    if not usable:
        return []
    n = len(usable[0]["daily_visits"])
    half = max(n // 2, 1)
    first_sum = sum(sum(g["daily_visits"][:half]) for g in usable)
    second_sum = sum(sum(g["daily_visits"][n - half:]) for g in usable)
    drift = second_sum / max(first_sum, 1)
    scored = []
    for game in games:
        try:
            if game["visits"] >= ELIGIBLE_MAX_VISITS:
                continue
            feats = game_features(game, drift)
        except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError):
            continue
        prob = breakout_probability(feats)
        young = feats["young"] == 1.0
        scored.append((prob, game["id"], young))
    scored.sort(key=lambda row: (-row[0], row[1]))
    if not scored or scored[0][0] < GATE or drift < DRIFT_FLOOR:
        return []
    pool = [row for row in scored if not (row[2] and drift < YOUNG_DRIFT)]
    picks = [gid for prob, gid, _ in pool if prob >= PICK_THRESH][:MAX_PICKS]
    i = 0
    while len(picks) < MIN_PICKS and i < len(pool):
        if pool[i][1] not in picks:
            picks.append(pool[i][1])
        i += 1
    return picks


def main(argv):
    if len(argv) >= 3:
        input_path, output_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return 0
        case_id = names[0][:-3]
        input_path = os.path.join(in_dir, names[0])
        output_path = os.path.join("/output", case_id + ".out")
    with open(input_path, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
