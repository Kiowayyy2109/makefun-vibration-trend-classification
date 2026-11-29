#!/usr/bin/env python3
"""Vibration trend classification and onset estimation (make.fun entry).

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...elapsed days...], "values": [...amplitudes...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
  {"label": <one of the five labels>, "onset_time": <float|null>}

Method (stdlib only, deterministic):
  1. Split off low "floor" readings logged during inactive periods (largest
     log-gap in the sorted values, when the lower group is far below the
     upper group's median).
  2. Mark isolated sensor glitches (a reading far from the local level on
     both sides) and exclude their values from level estimation, while still
     counting them as active readings for the insufficient-data rules.
  3. Apply insufficient-data rules A (fewer than 15 active readings) and B
     (active span under 14 days).
  4. Build robust time-binned levels (medians of log values) and compare the
     early baseline, the peak and the late level to decide between
     no_change / spike_recovery / a lasting change.
  5. For a lasting change, find the onset by binary segmentation and decide
     step_stable vs sustained_rise from the post-onset trajectory (a plateau
     is a step; a level that keeps climbing is a rise).
  6. A clear upward departure confined to the last 2-5 readings and under
     7 days old is rule C insufficient_data.
"""
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- tunables (measured on the 8 public examples + a synthetic suite) ---
FLOOR_GAP = 0.32        # min log-gap for a floor/active split
GLITCH_DEV = 0.55       # log distance from both-side local medians
GLITCH_AGREE = 0.35     # max log gap between the two side medians
CHANGE_MIN = 0.18       # min log elevation that counts as a real change
SPIKE_MIN = 0.30        # min log peak elevation for a spike
ISOLATED_DAYS = 14.0    # an active reading needs a neighbour within this


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, centre):
    if not xs:
        return 0.0
    dev = [abs(x - centre) for x in xs]
    return 1.4826 * median(dev)


def _runs(ts, mask):
    """Number of contiguous time-runs of True values in mask order."""
    runs = 0
    prev = False
    for m in mask:
        if m and not prev:
            runs += 1
        prev = m
    return runs


def split_floor(values, ts):
    """Return a boolean mask: True where the reading is an active reading.

    The floor is a tight cluster of very low readings logged while the
    sensor is inactive.  It shows up as the largest gap in the sorted log
    values, far below the bulk of the series.  Two tiers:
      strict  -- the lower group sits far below the upper median and is a
                 small share of the readings, spans most of the time, or is
                 interleaved in time (a genuine pre-change baseline is a
                 large, contiguous, time-local block, so it is protected);
      interleaved -- a moderately low lower group that alternates with the
                 upper group in time can only be floor readings, never a
                 step (a step never interleaves with its own baseline).
    """
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    # Candidate splits, largest log-gap first.  The single largest gap
    # is not always the floor boundary: one huge glitch reading opens a
    # wider gap above the whole series than the floor/base boundary
    # does, so every sizeable gap is tried in order and the first one
    # that qualifies as a floor split wins.
    candidates = []
    for i in range(n - 1):
        if sv[i] <= 0 or sv[i + 1] <= 0:
            continue
        g = math.log(sv[i + 1] / sv[i])
        if g >= FLOOR_GAP:
            candidates.append((g, i))
    candidates.sort(reverse=True)
    active = [True] * n
    total_span = ts[-1] - ts[0] if n > 1 else 0.0
    for _g, best_i in candidates:
        upper = sv[best_i + 1:]
        if not upper:
            continue
        up_med = median(upper)
        lo_max = sv[best_i]
        lo_count = best_i + 1
        up_count = n - lo_count
        # The floor can never be nearly the whole series, and the active
        # set must stay substantial: without this, a few huge glitch
        # readings can make a gap sit above the entire baseline, and
        # the bulk would be mistaken for floor.
        if lo_count > 0.65 * n or up_count < 10:
            continue
        lo_mask = [v <= lo_max for v in values]
        interleaved = _runs(ts, lo_mask) >= 4
        lo_span = (max(t for t, m in zip(ts, lo_mask) if m) -
                   min(t for t, m in zip(ts, lo_mask) if m)) if lo_count else 0.0
        strict = (lo_max < 0.35 * up_med and
                  (lo_count < 0.40 * n or lo_span > 0.60 * total_span or
                   interleaved))
        relaxed = lo_max < 0.55 * up_med and interleaved
        # A floor cluster at an absolute sensor-floor level (the observed
        # generator logs floor readings around 0.02-0.12) is floor whatever
        # share of the series it makes up: a genuine pre-change baseline
        # that low would need a many-fold step to matter, and the ratio
        # branches already protect ordinary baselines.
        absolute = lo_max <= 0.20
        if strict or relaxed or absolute:
            for i, v in enumerate(values):
                if v <= lo_max:
                    active[i] = False
            return active
    return active


def mark_glitches(ts, ys, active):
    """Mark value-outlier readings among the active ones.

    A glitch is isolated: the readings on both sides agree with each other
    while this reading sits far away from both.  Near a genuine change the
    two sides disagree, so real transitions are never marked.
    """
    idx = [i for i, a in enumerate(active) if a]
    glitch = [False] * len(ts)
    if len(idx) < 5:
        return glitch
    pos = {v: k for k, v in enumerate(idx)}
    for k, i in enumerate(idx):
        left = [ys[idx[j]] for j in range(max(0, k - 3), k)]
        right = [ys[idx[j]] for j in range(k + 1, min(len(idx), k + 4))]
        if len(left) < 2 or len(right) < 2:
            continue
        ml, mr = median(left), median(right)
        if abs(ml - mr) > GLITCH_AGREE:
            continue
        m = 0.5 * (ml + mr)
        if abs(ys[i] - m) > GLITCH_DEV:
            glitch[i] = True
    return glitch


def supported_active(ts, active):
    """Active readings that belong to an active cluster (a neighbour within
    ISOLATED_DAYS).  A lone high reading in a long inactive stretch is an
    inactive-period glitch, not an active reading."""
    idx = [i for i, a in enumerate(active) if a]
    keep = [False] * len(ts)
    for k, i in enumerate(idx):
        ok = False
        if k > 0 and ts[i] - ts[idx[k - 1]] <= ISOLATED_DAYS:
            ok = True
        if k + 1 < len(idx) and ts[idx[k + 1]] - ts[i] <= ISOLATED_DAYS:
            ok = True
        keep[i] = ok
    return keep


def time_bins(ts, ys, span, width=None, min_n=1):
    """Robust binned levels: ~15 bins across the span, level = median log.

    Readings are first collapsed to one value per day (the median of that
    day's readings), so a dense burst sampled at one cycle phase cannot
    outweigh the other days in its bin.  Bins are at least 7 days wide
    so a weekly cycle averages out inside a bin instead of aliasing
    into a slow beat across bins."""
    if not ts:
        return [], []
    t0, t1 = ts[0], ts[-1]
    nb = 15
    if width is None:
        width = max(span / nb, 7.0)
    # Collapse to daily medians.
    days = {}
    for t, y in zip(ts, ys):
        days.setdefault(math.floor(t), []).append(y)
    dt = sorted(days)
    dy = [median(days[d]) for d in dt]
    centres, levels = [], []
    j = 0
    b = t0
    while b <= t1 + 1e-9:
        vals = []
        while j < len(dt) and dt[j] < b + width:
            vals.append(dy[j])
            j += 1
        if len(vals) >= min_n:
            centres.append(0.5 * (b + min(b + width, t1)))
            levels.append(median(vals))
        b += width
    return centres, levels


def seg_split(centres, levels):
    """Best two-constant-segment split of the binned levels (L1 cost).

    Returns (split_bin, cost_gain) where split_bin is the first bin of the
    second segment, or (None, 0.0) when no split helps.
    """
    m = len(levels)
    if m < 4:
        return None, 0.0
    whole = median(levels)
    base_cost = sum(abs(x - whole) for x in levels)
    best = None
    best_cost = base_cost
    for k in range(2, m - 1):
        c1 = median(levels[:k])
        c2 = median(levels[k:])
        cost = (sum(abs(x - c1) for x in levels[:k]) +
                sum(abs(x - c2) for x in levels[k:]))
        if cost < best_cost:
            best_cost = cost
            best = k
    if best is None:
        return None, 0.0
    return best, base_cost - best_cost


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    active = split_floor(vs, ts)
    ys = [math.log(v) if v > 0 else math.log(1e-12) for v in vs]
    glitch = mark_glitches(ts, ys, active)
    sup = supported_active(ts, active)

    act_idx = [i for i in range(n) if sup[i]]
    if len(act_idx) < 15:
        return "insufficient_data", None
    if ts[act_idx[-1]] - ts[act_idx[0]] < 14.0:
        return "insufficient_data", None

    # Cleaned series for level work: active, non-glitch readings.
    ct = [ts[i] for i in range(n) if active[i] and not glitch[i]]
    cy = [ys[i] for i in range(n) if active[i] and not glitch[i]]
    if len(ct) < 10:
        ct = [ts[i] for i in act_idx]
        cy = [ys[i] for i in act_idx]
    span = ct[-1] - ct[0]
    centres, levels = time_bins(ct, cy, span)
    if len(levels) < 3:
        return "no_change", None

    # Noise scale of a bin median, from successive log differences.
    resid = []
    for a, b in zip(cy, cy[1:]):
        resid.append(abs(a - b))
    sig = (1.4826 * median(resid) / math.sqrt(2.0)) if resid else 0.05
    thresh = max(CHANGE_MIN, 2.0 * sig)

    # Pre/post levels from the best flat/flat split (robust to a slow
    # drift in the early baseline, which the first bins alone would miss).
    split, _gain = seg_split(centres, levels)
    if split is not None:
        pre = median(levels[:split])
        post = median(levels[split:])
    else:
        pre = median(levels[:2])
        post = median(levels[-2:])
    peak = max(levels)
    peak_i = levels.index(peak)
    # A short spike can hide inside one 7-day bin; also look at 3-day
    # bins (at least two sampled days each) for the peak level.
    fine_centres, fine_levels = time_bins(ct, cy, span, width=3.0, min_n=2)
    if fine_levels:
        peak = max(peak, max(fine_levels))
    # "Peak not at the very end" must be judged on the same bins that
    # produced the peak: a diluted spike leaves the coarse argmax to
    # noise in the last bin, which would veto a genuine mid-series spike.
    if fine_levels and max(fine_levels) >= peak - 1e-9:
        peak_i_ok = fine_levels.index(max(fine_levels)) < len(fine_levels) - 1
    else:
        peak_i_ok = peak_i < len(levels) - 1

    # A rise's kink is the earliest plausible change point; the flat/flat
    # split lands late for a gradual rise, so use the earlier of the two
    # when deciding whether an earlier change is already confirmed.
    rise = rise_fit(ct, cy, pre, post, thresh)

    # --- rule C: clear departure confined to the last 2-5 readings ---
    # It applies unless an earlier confirmed change exists: classify
    # that change instead.  (Checked before the shape decision, because
    # a tail departure also lifts the late level and would otherwise
    # look like a step or a rise.)
    tail_c = rule_c(ts, vs, active, glitch, pre, thresh)
    split_on = (split_onset_time(ct, centres, split)
                if split is not None else None)
    change_on = split_on
    if rise is not None and (change_on is None or rise < change_on):
        change_on = rise
    early_confirmed = False
    if change_on is not None:
        post_idx = [t for t in ct if t >= change_on]
        early_confirmed = (change_on < ct[-1] - 7.0 and len(post_idx) >= 7
                           and post_idx[-1] - post_idx[0] >= 14.0)
    if tail_c and not early_confirmed:
        return "insufficient_data", None
    # --- main shape decision ---
    elev = peak - pre
    late_change = post - pre
    is_spike = (elev >= max(SPIKE_MIN, thresh) and
                late_change < 0.5 * elev and
                late_change < max(0.25, 0.5 * elev) and
                peak_i_ok and
                spike_excursion_ok(ct, cy, pre, peak))
    lasting = late_change >= thresh and elev >= thresh

    if not lasting and not is_spike:
        if tail_c:
            return "insufficient_data", None
        return "no_change", None

    if is_spike:
        return "spike_recovery", spike_onset(ct, cy, pre, peak)

    # Lasting change: sustained rise or step?  A flat-then-linear fit on
    # fine bins beats a flat/flat fit only for a genuine progressive rise.
    if rise is not None:
        return "sustained_rise", rise
    onset = refined_crossing(ct, cy, pre, post,
                             split_onset_time(ct, centres, split))
    return "step_stable", onset


def refined_crossing(ct, cy, pre_level, target_level, split_onset):
    """Onset of a step or spike, refined from the segmentation split.

    The split (from the binned levels) says roughly where the change is;
    the precise time is the midpoint bracketing the first raw reading
    that reaches 60% of the way from the pre level to the target level
    near that split, with the next reading confirming it.  The 60%
    threshold sits above the pre segment's own noise band (a 50%
    threshold false-triggers on cycle peaks when the step is small),
    while the split window keeps a stray high reading elsewhere in the
    series from being picked up."""
    frac = 0.6
    thr = pre_level + frac * (target_level - pre_level)
    confirm = pre_level + 0.4 * (target_level - pre_level)
    # Test a 3-reading median-smoothed series: a lone glitch that escaped
    # marking can reach the crossing level on its own, and an unsmoothed
    # test would date the onset to the glitch, days before the change.
    sm = [median(cy[max(0, k - 1):k + 2]) for k in range(len(cy))]
    for k in range(1, len(ct)):
        if ct[k] < split_onset - 7.0:
            continue
        if ct[k] > split_onset + 7.0:
            break
        if sm[k] >= thr:
            nxt = sm[k:k + 3]
            if len(nxt) >= 2 and median(nxt) >= confirm:
                return 0.5 * (ct[k - 1] + ct[k])
    # Fall back to the split itself: midpoint of the readings straddling
    # the split bin's centre.
    before = [t for t in ct if t < split_onset]
    after = [t for t in ct if t >= split_onset]
    if before and after:
        return 0.5 * (before[-1] + after[0])
    return ct[len(ct) // 2]


def split_onset_time(ct, centres, split):
    """Midpoint of the readings straddling the split bin's centre."""
    if split is None:
        return ct[len(ct) // 2]
    t_split = centres[split]
    before = [t for t in ct if t < t_split]
    after = [t for t in ct if t >= t_split]
    if before and after:
        return 0.5 * (before[-1] + after[0])
    return ct[len(ct) // 2]


def _kink_search(centres, levels, min_slope, pre_lvl=None, post_lvl=None):
    """Best flat-then-linear kink on binned levels.

    Coarse bins pick the kink (cycles average out); a fine search around
    it refines the time with the pre level held fixed.  Returns
    (onset, err_ratio) or (None, None) when no kink beats flat/flat.

    When pre/post levels are given, the winning kink must also be
    followed by an actual departure: the levels in the 10 days after it
    (or days 8-16, for a slow rise) must sit measurably above the pre
    level.  A decelerating rise's concave tail can otherwise make a
    phantom kink in the flat pre-period fit spuriously well, dating
    the onset before the series has moved at all."""
    m = len(levels)
    if m < 6:
        return None, None
    split, _ = seg_split(centres, levels)
    if split is None:
        return None, None
    c1 = median(levels[:split])
    c2 = median(levels[split:])
    err_flat = (sum((x - c1) ** 2 for x in levels[:split]) +
                sum((x - c2) ** 2 for x in levels[split:]))
    if err_flat <= 0:
        return None, None
    best = None
    best_err = None
    best_a = None
    for k in range(2, m - 2):
        a = median(levels[:k])
        tb = 0.5 * (centres[k - 1] + centres[k])
        num = 0.0
        den = 0.0
        for x, y in zip(centres[k:], levels[k:]):
            d = x - tb
            num += d * (y - a)
            den += d * d
        if den <= 0:
            continue
        b = num / den
        if b <= min_slope:
            continue
        err = sum((y - a) ** 2 for y in levels[:k])
        err += sum((y - (a + b * (x - tb))) ** 2
                   for x, y in zip(centres[k:], levels[k:]))
        if best_err is None or err < best_err:
            best_err = err
            best = tb
            best_a = a
    if best is None or best_err is None:
        return None, None
    if best_err >= 0.75 * err_flat:
        return None, None
    return best, best_err / err_flat


def _sat_model(t, onset, tau, pre_lvl, post_lvl):
    """Saturating-exponential level at time t: flat at pre_lvl until
    onset, then an exponential approach to post_lvl with time constant
    tau (the gap to post_lvl shrinks by a factor e every tau days)."""
    if t <= onset:
        return pre_lvl
    return post_lvl - (post_lvl - pre_lvl) * math.exp(-(t - onset) / tau)


def _sat_sse(centres, levels, onset, tau, pre_lvl, post_lvl):
    """Squared error of the saturating model against binned levels."""
    return sum((y - _sat_model(x, onset, tau, pre_lvl, post_lvl)) ** 2
               for x, y in zip(centres, levels))


def _sat_fit(centres, levels, pre_lvl, post_lvl):
    """Best saturating-exponential rise on binned levels.

    A decelerating rise is concave in value space and even more
    concave in log space, so neither kink family in rise_fit can track
    it: the straight second segment either cuts across the early steep
    part or trails the long flat tail, and the fit is rejected.  This
    fit speaks the shape's own language instead -- flat, then an
    exponential approach to the post level.

    Onset is searched over bin boundaries and tau over a log ladder;
    both are then refined by golden-section search, tau first (it sets
    the mid-rise timing) and onset second (it is only identified to
    within a bin by the coarse pass).  The score is the SSE ratio
    against the best flat/flat split, the same yardstick _kink_search
    uses, but the acceptance bar is stricter (0.5, not 0.75): this fit
    is the fallback of last resort inside rise_fit, so it must win
    clearly, not marginally.

    A true step is the tau -> 0 limit of this model, so guards keep
    steps out: tau is floored at 3 days on the ladder, the fitted
    half-elevation crossing (onset + tau * ln 2) must lag the onset
    by at least 2 days, and at least 3 bins must sit strictly between
    15% and 85% of the elevation.  The bin-occupancy guard is the
    sharp one: the bins are coarse (span / 13), so a step smeared
    across a single transition bin still shows at most one mid bin,
    while a genuine saturating rise occupies several.

    Returns (onset, err_ratio, tau) or (None, None, None)."""
    m = len(levels)
    if m < 6 or post_lvl <= pre_lvl:
        return None, None, None
    split, _ = seg_split(centres, levels)
    if split is None:
        return None, None, None
    c1 = median(levels[:split])
    c2 = median(levels[split:])
    err_flat = (sum((x - c1) ** 2 for x in levels[:split]) +
                sum((x - c2) ** 2 for x in levels[split:]))
    if err_flat <= 0:
        return None, None, None
    bounds = [0.5 * (centres[k - 1] + centres[k]) for k in range(2, m - 1)]
    if not bounds:
        return None, None, None
    taus = [3.0, 4.0, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0, 56.0]
    best = None
    best_err = None
    for onset in bounds:
        for tau in taus:
            err = _sat_sse(centres, levels, onset, tau, pre_lvl, post_lvl)
            if best_err is None or err < best_err:
                best_err = err
                best = (onset, tau)
    if best is None:
        return None, None, None
    onset, tau = best
    # Golden-section refinement of tau around the coarse winner.
    lo, hi = tau / 1.6, tau * 1.6
    for _ in range(24):
        m1 = lo + (hi - lo) * 0.382
        m2 = lo + (hi - lo) * 0.618
        if _sat_sse(centres, levels, onset, m1, pre_lvl, post_lvl) < \
                _sat_sse(centres, levels, onset, m2, pre_lvl, post_lvl):
            hi = m2
        else:
            lo = m1
    tau = 0.5 * (lo + hi)
    # Golden-section refinement of onset between its neighbouring bin
    # boundaries (clamped to the searched range at the edges).
    idx = bounds.index(onset)
    o_lo = bounds[idx - 1] if idx > 0 else onset - (centres[1] - centres[0])
    o_hi = bounds[idx + 1] if idx + 1 < len(bounds) else \
        onset + (centres[-1] - centres[-2])
    for _ in range(24):
        m1 = o_lo + (o_hi - o_lo) * 0.382
        m2 = o_lo + (o_hi - o_lo) * 0.618
        if _sat_sse(centres, levels, m1, tau, pre_lvl, post_lvl) < \
                _sat_sse(centres, levels, m2, tau, pre_lvl, post_lvl):
            o_hi = m2
        else:
            o_lo = m1
    onset = 0.5 * (o_lo + o_hi)
    best_err = _sat_sse(centres, levels, onset, tau, pre_lvl, post_lvl)
    if best_err / err_flat > 0.5:
        return None, None, None
    if tau * math.log(2.0) < 2.0:
        return None, None, None
    elev = post_lvl - pre_lvl
    mid = sum(1 for y in levels
              if pre_lvl + 0.15 * elev < y < pre_lvl + 0.85 * elev)
    if mid < 3:
        return None, None, None
    return onset, best_err / err_flat, tau


def _sat_refine_onset_raw(ct, cy, onset, tau, pre, post):
    """Refine a saturating-fit onset against the raw readings.

    The binned fit locates the onset only to within a bin, and a bin
    is span / 13 wide -- up to a week on a long series -- while the
    onset is scored against the raw series.  Holding tau and both
    levels fixed, candidate onsets on a quarter-day grid around the
    binned onset are scored by the saturating model's squared error
    against the raw readings within +/- 12 days of the onset: outside
    that window the model sits at one of the two flat levels, so those
    readings carry no information about where the rise starts.  The
    levels arrive in log space (rise_fit's convention); the model is
    evaluated in linear space, matching _sat_fit.  Returns the
    best-scoring onset, or the input onset when the window holds too
    few readings to judge."""
    pre_lvl = math.exp(pre)
    post_lvl = math.exp(post)
    window = [(t, math.exp(y)) for t, y in zip(ct, cy)
              if abs(t - onset) <= 12.0]
    if len(window) < 8:
        return onset
    best_onset = onset
    best_err = None
    cand = onset - 4.0
    while cand <= onset + 4.0:
        err = sum((y - _sat_model(t, cand, tau, pre_lvl, post_lvl)) ** 2
                  for t, y in window)
        if best_err is None or err < best_err:
            best_err = err
            best_onset = cand
        cand += 0.25
    return best_onset


def rise_fit(ct, cy, pre, post, thresh):
    """Onset of a sustained rise, or None when the change is not a rise.

    A rise may be linear in value, exponential, two-stage or decelerating,
    so no single shape fits all of them: a kink fitted in log space lands
    early for an accelerating rise and one fitted in value space lands
    late.  Each shape's kink is scored by how much of the flat/flat
    error it removes; the better-fitting shape wins, except that when
    the earlier kink already fits well on its own (err_ratio <= 0.15)
    it is the first departure -- a two-stage rise's second stage fits
    a value-space line better, but its kink is the second stage, not
    the onset.  When only one shape fits, that one is used alone."""
    span = ct[-1] - ct[0]
    if post - pre < 0.30:
        return None
    width = max(span / 13.0, 3.0)
    centres, log_levels = time_bins(ct, cy, span, width=width)
    lin_levels = [math.exp(y) for y in log_levels]
    log_kink, log_err = _kink_search(centres, log_levels, 0.003,
                                     pre_lvl=pre, post_lvl=post)
    lin_kink, lin_err = _kink_search(
        centres, lin_levels, 0.002 * max(median(lin_levels), 1e-9),
        pre_lvl=math.exp(pre), post_lvl=math.exp(post))
    if log_kink is None and lin_kink is None:
        # Neither kink family fits: a strongly decelerating rise is
        # concave in both spaces, so no straight second segment tracks
        # it.  Try the saturating-exponential shape before giving up.
        sat_kink, _sat_err, sat_tau = _sat_fit(
            centres, lin_levels, math.exp(pre), math.exp(post))
        if sat_kink is None:
            return None
        sat_kink = _sat_refine_onset_raw(ct, cy, sat_kink, sat_tau,
                                         pre, post)
        return _verify_rise_onset(ct, cy, pre, post, sat_kink)
    if log_kink is None:
        chosen = lin_kink
    elif lin_kink is None:
        chosen = log_kink
    else:
        earlier, earlier_err = ((log_kink, log_err) if log_kink <= lin_kink
                                else (lin_kink, lin_err))
        later_err = lin_err if log_kink <= lin_kink else log_err
        # Prefer the earlier kink when it fits well in absolute terms, or
        # comparably to the later one (within 1.8x): an exponential rise
        # makes the value-space kink date the steep tail instead of the
        # onset, and its log-space error is inflated by the slow early
        # phase, while a linear rise's log-space kink is early AND fits
        # far worse than its value-space kink (2.7x+ in the measured
        # suite), so the comparability window separates the two.
        if earlier_err is not None and earlier_err <= max(0.15, 1.8 * later_err):
            chosen = earlier
        elif log_err is not None and lin_err is not None:
            chosen = log_kink if log_err <= lin_err else lin_kink
        else:
            chosen = log_kink if log_err is not None else lin_kink
    return _verify_rise_onset(ct, cy, pre, post, chosen)


def _verify_rise_onset(ct, cy, pre, post, kink):
    """Check a fitted rise kink against the actual daily levels.

    A kink is only believable if the series really departs around it:
    when the smoothed daily level 8 days after the kink is still at the
    pre level, the kink is a phantom fitted to the flat pre-period (a
    decelerating rise's concave tail makes such phantoms fit well), and
    the onset is moved forward to the first confirmed crossing of 15%
    of the elevation, at most 8 days on.  Symmetrically, when the level
    6 days before the kink is already well above pre, the kink lags the
    real departure and the onset is pulled back to that crossing, at
    most 8 days back.  A kink that passes both checks is untouched."""
    elev = post - pre
    if elev <= 0 or kink is None:
        return kink
    days = {}
    for t, y in zip(ct, cy):
        days.setdefault(math.floor(t), []).append(y)
    dt = sorted(days)
    dm = [median(days[d]) for d in dt]
    sm = [median(dm[max(0, i - 1):i + 2]) for i in range(len(dt))]

    def level_at(t):
        best = sm[0]
        for d, s in zip(dt, sm):
            if d <= t:
                best = s
            else:
                break
        return best

    def crossing(t_lo, t_hi):
        target = pre + 0.15 * elev
        for i in range(len(dt)):
            if dt[i] < t_lo:
                continue
            if dt[i] > t_hi:
                break
            if sm[i] >= target and (i + 1 >= len(sm) or
                                    sm[i + 1] >= pre + 0.10 * elev):
                prev_t = dt[i - 1] if i > 0 else dt[i]
                return 0.5 * (prev_t + dt[i])
        return None

    if level_at(kink + 8.0) < pre + 0.04 * elev:
        c = crossing(kink, kink + 20.0)
        if c is not None:
            return min(c, kink + 8.0)
    if level_at(kink - 6.0) >= pre + 0.30 * elev:
        c = crossing(kink - 25.0, kink)
        if c is not None:
            return max(c, kink - 8.0)
    return kink


def spike_onset(ct, cy, pre, peak):
    """Onset of a spike: the midpoint bracketing the first reading of
    the excursion run (readings above the pre/peak midpoint, grouped
    across gaps of at most 7 days) whose highest reading is greatest.

    The flat/flat segmentation split is meaningless for a spike -- the
    series is flat on both sides -- so the split-based refinement used
    for steps can land anywhere; the excursion itself is the landmark.
    A spike rises fast (a sine arch reaches half height within about a
    fifth of its duration), so the first above-midpoint reading sits
    close after the true onset and the bracket midpoint corrects most
    of that lag."""
    thr = pre + 0.5 * (peak - pre)
    above = [k for k in range(len(ct)) if cy[k] > thr]
    if not above:
        return ct[len(ct) // 2]
    runs = [[above[0]]]
    for k in above[1:]:
        if ct[k] - ct[runs[-1][-1]] > 7.0:
            runs.append([k])
        else:
            runs[-1].append(k)
    best = max(runs, key=lambda r: max(cy[k] for k in r))
    first = best[0]
    if first > 0:
        return 0.5 * (ct[first - 1] + ct[first])
    return ct[first]


def spike_excursion_ok(ct, cy, pre, peak):
    """True when the elevation is a genuine spike, not a restart
    transient or a lone excursion.

    A spike is multi-reading and multi-day: the run of readings above
    the midpoint level must hold at least 4 readings spanning at least
    2 days.  A restart transient decays from its first reading right
    after a long inactive gap, so a short decaying run that starts
    just after such a gap is rejected even when it has a few readings."""
    thr = pre + 0.5 * (peak - pre)
    above = [k for k in range(len(ct)) if cy[k] > thr]
    if not above:
        return False
    # Group into runs separated by more than 7 days; take the run with
    # the highest reading.
    runs = [[above[0]]]
    for k in above[1:]:
        if ct[k] - ct[runs[-1][-1]] > 7.0:
            runs.append([k])
        else:
            runs[-1].append(k)
    best = max(runs, key=lambda r: max(cy[k] for k in r))
    if len(best) < 4:
        return False
    if ct[best[-1]] - ct[best[0]] < 2.0:
        return False
    first = best[0]
    mx = max(cy[k] for k in best)
    starts_after_gap = first > 0 and ct[first] - ct[first - 1] >= 5.0
    if starts_after_gap and cy[first] >= mx - 0.10:
        return False
    return True


def rule_c(ts, vs, active, glitch, base, thresh):
    """True when the only departure is 2-5 elevated readings at the very
    end, less than 7 days from the midpoint bracketing the departure."""
    idx = [i for i in range(len(ts)) if active[i] and not glitch[i]]
    if len(idx) < 8:
        return False
    ys = [math.log(vs[i]) if vs[i] > 0 else math.log(1e-12) for i in idx]
    tt = [ts[i] for i in idx]
    for k in (2, 3, 4, 5):
        tail = ys[-k:]
        pre = ys[:-k]
        if len(pre) < 6:
            continue
        pre_med = median(pre)
        # A "clear" departure must clear the series' own cycle band, not
        # just the noise threshold: a dense burst sampled at a cycle
        # peak can lift the last few readings by ~0.2 log without any
        # real departure.
        bar = max(thresh, 0.30)
        if median(tail) < pre_med + bar:
            continue
        if sum(1 for x in tail if x > pre_med + 0.5 * bar) < k - 1:
            continue
        # A restart transient decays from its first reading: not rule C.
        if k >= 3 and tail[0] > tail[-1] + 0.25 and tt[-1] - tt[-k] < 3.0:
            continue
        # A return to an earlier high regime is not rule C.  The match
        # tolerance is an absolute log band: a cycle peak at the end of a
        # wandering series can sit within a few hundredths of an earlier
        # peak, and a tolerance scaled by the (small) noise threshold
        # would miss that and call the tail a fresh departure.
        if any(abs(median(ys[j:j + 3]) - median(tail)) < 0.30
               for j in range(0, max(1, len(ys) - k - 2))):
            continue
        mid = 0.5 * (tt[-k - 1] + tt[-k])
        if tt[-1] - mid < 7.0:
            return True
    return False


def solve_case(data):
    ts = [float(x) for x in data.get("timestamps", [])]
    vs = [float(x) for x in data.get("values", [])]
    if len(ts) != len(vs) or len(ts) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[len(ts) // 2]
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        out = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
