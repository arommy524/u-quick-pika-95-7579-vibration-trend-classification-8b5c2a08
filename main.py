"""Vibration trend classification and onset estimation.

Reads one JSON-line case (timestamps, values) from MAKEFUN_INPUT_DIR,
writes one JSON line {"label": ..., "onset_time": ...} to
MAKEFUN_OUTPUT_DIR with the same stem. Pure Python 3.13 standard
library, fully deterministic (no randomness, no wall clock).

Method (all work in log space, where level changes are ratios):
  1. Split floor (inactive, near-zero) readings from active ones by
     the largest multiplicative gap at a low absolute level.
  2. Rules A/B on the active readings (glitches count as readings).
  3. Remove isolated glitches for level work, smooth the active level
     with a running median, anchor the baseline on the earliest
     readings, and look for sustained departures.
  4. A departure is a change only if it does not return to the
     baseline and rise again (cycle / recurring regime), is not a
     decaying transient, and meets the confirmed-change counts/spans.
     Shape decides the label: keeps rising, flat plateau, or rises
     then recovers (spike). Onset is the level-midpoint crossing for
     a step or spike, and a 5-reading-mean significance test for a
     rise. A short elevated tail at the very end is rule C.
"""

import json
import math
import os

DELTA = 0.12          # log departure threshold (~13%)
FLOOR_ABS = 0.15      # a floor gap must sit below this absolute value
GAP_RATIO = 1.5       # multiplicative gap that marks the floor boundary
SMOOTH_WIN = 5        # running-median window (readings) for the level
GLITCH_DEV = 0.45     # log deviation from neighbours that marks a glitch
SPIKE_MIN = 0.35      # log peak height a spike needs above baseline
LEVEL_MATCH = 0.12    # log tolerance for "same regime as before"


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def running_median(xs, win=SMOOTH_WIN):
    n = len(xs)
    half = win // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(xs[lo:hi]))
    return out


def floor_split(t, v):
    """Return the active (time, value) pairs, floor readings excluded.

    The floor/active boundary is the largest multiplicative gap at a
    low absolute level (the first gap can sit inside the floor cluster
    itself, e.g. 0.031 -> 0.046, and must not be taken).
    """
    n = len(v)
    sv = sorted(v)
    med = median(sv)
    best = None  # (ratio, a, b)
    for i in range(n - 1):
        a, b = sv[i], sv[i + 1]
        if a <= 0.0 or b >= med:
            continue
        if a < FLOOR_ABS:
            r = b / a
            if r >= GAP_RATIO and (best is None or r > best[0]):
                best = (r, a, b)
    if best is None:
        return list(zip(t, v))
    thr = math.sqrt(best[1] * best[2])
    return [(tt, xx) for tt, xx in zip(t, v) if xx > thr]


def mark_glitches(y):
    """Flag isolated readings far from their neighbours.

    A reading is a glitch when it deviates strongly from the median of
    its +-4 neighbours and the series returns to that median within
    the next two readings (a real step never returns).
    """
    n = len(y)
    bad = [False] * n
    for i in range(n):
        lo = i - 4
        if lo < 0:
            lo = 0
        hi = i + 5
        if hi > n:
            hi = n
        neigh = [y[j] for j in range(lo, hi) if j != i]
        if not neigh:
            continue
        m = median(neigh)
        if abs(y[i] - m) > GLITCH_DEV:
            # A multi-reading departure is not a glitch: if either
            # immediate neighbour is elevated in the same direction,
            # this reading is part of a spike/step, not isolated.
            same_dir = False
            for j in (i - 1, i + 1):
                if 0 <= j < n and (y[j] - m) * (y[i] - m) > 0 \
                        and abs(y[j] - m) > 0.25:
                    same_dir = True
                    break
            if same_dir:
                continue
            ret = False
            for j in (i + 1, i + 2):
                if j < n and abs(y[j] - m) <= 0.25:
                    ret = True
                    break
            if ret:
                bad[i] = True
    return bad


def classify(t, v):
    active = floor_split(t, v)
    na = len(active)
    if na < 15:
        return "insufficient_data", None
    if active[-1][0] - active[0][0] < 14.0:
        return "insufficient_data", None

    at = [a for a, _ in active]
    y = [math.log(x) for _, x in active]
    bad = mark_glitches(y)
    ct = [at[i] for i in range(na) if not bad[i]]
    cy = [y[i] for i in range(na) if not bad[i]]
    cv = [math.exp(yy) for yy in cy]
    if len(ct) < 15:
        return "insufficient_data", None

    s = running_median(cy)
    nc = len(s)

    # Baseline anchor: median of the smoothed level over the first
    # quarter, and a trimmed median of the first twelve readings
    # (robust to a restart transient). The lower of the two protects
    # against an early onset contaminating the first quarter.
    k25 = max(6, nc // 4)
    l0_25 = median(s[:k25])
    first12 = sorted(cy[:min(12, nc)])
    trim = first12[2:len(first12) - 3] if len(first12) >= 6 else first12
    l0_12 = median(trim)
    l0 = min(l0_25, l0_12)

    # Episodes: sustained smoothed level above the baseline.
    above = [sv > l0 + DELTA for sv in s]
    eps = []
    i = 0
    while i < nc:
        if not above[i]:
            i += 1
            continue
        j = i
        while j + 1 < nc and (above[j + 1] or (j + 2 < nc and above[j + 2])):
            j += 1
        while j > i and not above[j]:
            j -= 1
        eps.append((i, j))
        i = j + 1

    def is_transient(a, b):
        """A brief rise that decays back (restart transient).

        A restart transient sits at the very start of the series; a
        mid-series departure that decays is a spike, not a transient.
        """
        early = a <= 10 or (ct[a] - ct[0]) <= 0.15 * (ct[-1] - ct[0])
        if not early:
            return False
        if b - a + 1 < 3:
            return True
        mid = (a + b) // 2
        first = median(s[a:mid + 1])
        second = median(s[mid + 1:b + 1]) if b > mid else first
        return first > second + 0.10

    def confirmed(a):
        """Confirmed-change counts/spans around the episode start."""
        pre_n = a  # cleaned readings strictly before the episode
        if pre_n < 6:
            return False
        if ct[a - 1] - ct[0] < 10.0:
            return False
        post_n = nc - a
        if post_n < 7:
            return False
        if ct[-1] - ct[a] < 14.0:
            return False
        return True

    def onset_step_spike(a, b):
        """Midpoint crossing between baseline and episode peak."""
        peak = max(s[a:b + 1])
        mid = 0.5 * (l0 + peak)
        k = a
        while k <= b and s[k] < mid:
            k += 1
        if k > b:
            k = b
        if k <= a:
            return ct[a]
        s0, s1 = s[k - 1], s[k]
        if s1 <= s0:
            return ct[k]
        f = (mid - s0) / (s1 - s0)
        if f < 0.0:
            f = 0.0
        if f > 1.0:
            f = 1.0
        return ct[k - 1] + f * (ct[k] - ct[k - 1])

    def onset_rise(a, b):
        """First 5-reading mean clearly above the pre-episode level.

        The early part of a rise hides inside the baseline cycles, so
        a level crossing is unreliable; a 5-reading mean above
        mu0 + 2*sigma0 (with a persistence check) pins the departure
        to the reading where the lift becomes systematic.
        """
        base = cv[:a] if a >= 6 else cv[:min(12, nc)]
        mu0 = median(base)
        mad = median([abs(x - mu0) for x in base])
        sig0 = max(1.4826 * mad, 0.05 * mu0)
        thr = mu0 + 2.0 * sig0
        lo = max(0, a - 20)
        hi = min(nc - 5, b)
        for i in range(lo, hi + 1):
            m5 = sum(cv[i:i + 5]) / 5.0
            m5n = sum(cv[i + 1:i + 6]) / 5.0
            if m5 > thr and m5n > thr:
                if i == 0:
                    return ct[0]
                return 0.5 * (ct[i - 1] + ct[i])
        return ct[a]

    # Episode features.
    feats = []
    for (a, b) in eps:
        peak = max(s[a:b + 1])
        lvl = median(s[a:b + 1])
        pre_level = median(s[max(0, a - 10):a]) if a >= 3 else l0
        if b + 1 < nc - 4:
            post_level = median(s[b + 1:min(nc, b + 11)])
        else:
            post_level = None
        returned = (post_level is not None
                    and post_level < pre_level + 0.6 * (peak - pre_level))
        feats.append({"peak": peak, "lvl": lvl, "returned": returned})

    # 1) Sustained change (level stays up): rise or step.
    for idx, (a, b) in enumerate(eps):
        f = feats[idx]
        if f["returned"]:
            continue
        if is_transient(a, b):
            continue
        # A return to an earlier high regime is not a new change.
        # (Only a sustained earlier departure counts as a regime;
        # a brief transient at the start does not.)
        if any(abs(f["lvl"] - feats[j]["lvl"]) <= LEVEL_MATCH
               and eps[j][1] - eps[j][0] + 1 >= 7
               for j in range(idx)):
            continue
        if not confirmed(a):
            continue
        tail_n = max(1, nc // 5)
        end_level = median(s[nc - tail_n:])
        peak_all = max(s[a:])
        if end_level < l0 + 0.5 * (peak_all - l0):
            continue
        # Compare the end level with the level just before it, using
        # only readings after the change (a window straddling the
        # change would fake a rise).
        prev = s[max(a, nc - 2 * tail_n):nc - tail_n]
        prev_level = median(prev) if len(prev) >= 3 else end_level
        if end_level > prev_level + 0.06:
            return "sustained_rise", onset_rise(a, b)
        return "step_stable", onset_step_spike(a, b)

    # 2) Spike: rises, then recovers to the baseline and stays there.
    for idx, (a, b) in enumerate(eps):
        f = feats[idx]
        if not f["returned"]:
            continue
        if is_transient(a, b):
            continue
        # A cycle bump is too small to be a spike, unless it is a
        # sharp multi-reading jump (a short spike is attenuated by
        # the running median, so its smoothed peak understates it).
        sharp = 0.0
        for j in range(max(1, a), b + 1):
            sharp = max(sharp, cy[j] - cy[j - 1])
        if f["peak"] - l0 < SPIKE_MIN and not (
                f["peak"] - l0 >= 0.20 and sharp >= 0.25):
            continue
        # A regime that recurs later is not a spike.
        if any(abs(f["lvl"] - feats[j]["lvl"]) <= LEVEL_MATCH
               and eps[j][1] - eps[j][0] + 1 >= 7
               for j in range(idx)):
            continue
        if any(abs(f["lvl"] - feats[j]["lvl"]) <= LEVEL_MATCH
               and eps[j][1] - eps[j][0] + 1 >= 7
               for j in range(idx + 1, len(eps))):
            continue
        if not confirmed(a):
            continue
        return "spike_recovery", onset_step_spike(a, b)

    # No confirmed change: rule C on the tail, else no change.
    base_thr = l0 + 0.5 * DELTA
    last_base = -1
    for i in range(nc):
        if cy[i] <= base_thr:
            last_base = i
    tail = list(range(last_base + 1, nc))
    elev = [i for i in tail if cy[i] > l0 + DELTA]
    if 2 <= len(elev) <= 5 and tail and elev[-1] == nc - 1:
        # A transient decaying back to the baseline is not rule C.
        if cy[nc - 1] <= l0 + 0.5 * DELTA:
            return "no_change", None
        # A return to an earlier high regime is not rule C. Only
        # episodes that end before the tail begins can be that regime
        # (the tail's own episode is the same departure).
        lvl = median([cy[i] for i in elev])
        if any(abs(lvl - feats[j]["lvl"]) <= LEVEL_MATCH
               and eps[j][1] < elev[0]
               and eps[j][1] - eps[j][0] + 1 >= 7
               for j in range(len(eps))):
            return "no_change", None
        # Rule C midpoint test on the full active timestamps.
        t_first = ct[elev[0]]
        t_pre = None
        for j in range(na - 1, -1, -1):
            if at[j] < t_first:
                t_pre = at[j]
                break
        if t_pre is None:
            return "no_change", None
        mid = 0.5 * (t_pre + t_first)
        if at[-1] - mid < 7.0:
            return "insufficient_data", None
        return "insufficient_data", None
    return "no_change", None


def run_case(ind, outd, stem):
    with open(os.path.join(ind, stem + ".in"), "r", encoding="utf-8") as f:
        data = json.load(f)
    t = data["timestamps"]
    v = data["values"]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = "no_change", None
    if label not in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = None
    if onset is not None:
        onset = round(float(onset), 4)
        if onset < t[0]:
            onset = float(t[0])
        if onset > t[-1]:
            onset = float(t[-1])
    out = {"label": label, "onset_time": onset}
    os.makedirs(outd, exist_ok=True)
    with open(os.path.join(outd, stem + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    stems = []
    try:
        for name in sorted(os.listdir(ind)):
            if name.endswith(".in"):
                stems.append(name[:-3])
    except OSError:
        pass
    for stem in stems:
        run_case(ind, outd, stem)


if __name__ == "__main__":
    main()
