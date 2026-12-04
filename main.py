"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes a ranked shortlist
of at most ten eligible game ids (under 25,000 total visits) to
/output/<id>.out. A game is picked when the forecaster expects it to pass
100,000 visits within the 30 days after the snapshot.

Method: for each eligible game, robust features are computed from its 14
daily visit counts and its metadata (a winsorized log-linear trend so one
spike day cannot fake growth, recent level, favorites share, session
length, age, spike-decay signals), and a logistic regression fitted on the
contest's 12 public practice snapshots turns them into a breakout
probability. Games are ranked by that probability. Only games clearing a
probability threshold are listed, at least three when any game clears the
gate, and brand-new launches are only listed in weeks where the whole
platform is drifting up. When no game looks like a breakout (or the week
is drifting down), the answer is an empty list: on a week where nothing
breaks out, any pick scores zero and an empty list scores full marks.

Pure standard library, no network, no randomness: the output is a pure
function of the input, so repeated runs are byte-identical.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression parameters fitted on the 12 public practice
# snapshots (leave-one-case-out: 88/96 dev points, 11 of 12 cases at or
# above the 0.4 bar). Features are standardized with the means and
# standard deviations below before the weights apply.
FEATURES = [
    "log_level", "rate", "rate7", "log_last3", "log_lastday",
    "log_visits", "log_fav", "sess", "log_age", "nz", "young",
    "log_spike", "mono", "growth", "drift", "rate_x_nz",
    "young_x_drift", "young_x_lastday", "decay", "tail_slope",
]
WEIGHTS = [
    0.6195795220694996, 0.275511096867668, -0.05524864071053705,
    0.21776392885943016, 0.40157839259592604, 0.22485940575786256,
    0.5193506358619155, 0.18202046950764544, -0.16904090232388364,
    0.0566169661231374, 0.01363677236326503, -0.3324817483931693,
    -0.1303978309097113, -0.21574572794386618, 0.3591739985399539,
    0.8660419813320741, 0.19189040993968817, 0.06758012241608079,
    -0.46613932416959497, -0.08164569609905996,
]
INTERCEPT = -5.078322654017647
MEANS = {
    "log_level": 4.631453409890013, "rate": 0.012414477542242772,
    "rate7": 0.01998997695237343, "log_last3": 4.681771836602874,
    "log_lastday": 4.696691057957081, "log_visits": 8.059431624644283,
    "log_fav": -2.98945641777236, "sess": 1.3898709677419354,
    "log_age": 3.572774634027272, "nz": 0.8522580645161291,
    "young": 0.12731182795698925, "log_spike": 0.6779396458949926,
    "mono": 0.4556823487146068, "growth": 1.0822966348687055,
    "drift": 1.2361409386922013, "rate_x_nz": 0.01106067141193984,
    "young_x_drift": 0.15551296212753818,
    "young_x_lastday": 0.7388117940211031, "decay": 0.5256841402985932,
    "tail_slope": 0.002640202340286729,
}
SDS = {
    "log_level": 1.5371925641759563, "rate": 0.0838945430911095,
    "rate7": 0.1170863096863966, "log_last3": 1.5891628910820608,
    "log_lastday": 1.6147923656720873, "log_visits": 1.3163214084674824,
    "log_fav": 0.5262923477725426, "sess": 0.7748135707201971,
    "log_age": 1.581743115502804, "nz": 0.2876971381497694,
    "young": 0.3333219561013634, "log_spike": 0.802604264262213,
    "mono": 0.19391496972317454, "growth": 1.9300752872984623,
    "drift": 0.21216732530204657, "rate_x_nz": 0.0628302591239019,
    "young_x_drift": 0.41353856481890816,
    "young_x_lastday": 1.9693267234741012, "decay": 0.6288553460729005,
    "tail_slope": 0.17631413386969672,
}

# Decision rule (tuned on the practice snapshots).
PICK_THRESH = 0.20   # list only games at least this likely to break out
GATE = 0.20          # best game must clear this, else answer empty
DRIFT_FLOOR = 1.07   # platform drift must clear this, else answer empty
MIN_PICKS = 3        # when the gate passes, list at least this many
YOUNG_DRIFT = 1.2    # brand-new launches need a week drifting this much

ELIGIBLE_MAX_VISITS = 25000
MAX_PICKS = 10


def _log_slope(points):
    """Slope of a log-linear fit over (day index, value) points."""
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
    med = statistics.median(vals) if vals else 0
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
    n = len(games[0]["daily_visits"])
    half = max(n // 2, 1)
    first_sum = sum(sum(g["daily_visits"][:half]) for g in games)
    second_sum = sum(sum(g["daily_visits"][n - half:]) for g in games)
    drift = second_sum / max(first_sum, 1)
    scored = []
    for game in games:
        try:
            if game["visits"] >= ELIGIBLE_MAX_VISITS:
                continue
            feats = game_features(game, drift)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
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
