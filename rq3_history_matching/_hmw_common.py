"""shared weekly-aggregation grid for the layer-1 (hmer) history-matching pipeline on sims
74/58/2. imported by both hmw_1_build_targets.py (observed targets) and hmw_2_gen_outputs.py
(simulator outputs) so the 21-week x 6-stratum grid — week boundaries, stratum order, and
126-target flatten order — is byte-identical on both sides.

one aggregation operator is applied to observed and model daily prevalence alike, which the
methods should state. the observed weekly target sums counts within the week before dividing
(sum positives / sum tests); this equals the num_tests-weighted mean of the daily rates, it
lifts sparse sims off the zero-floor, and it keeps the binomial SE valid. the model target
applies the same tests-weighted mean to the daily model prevalence, so the model target is
E[observed weekly prevalence] under the model. a plain unweighted daily-rate mean would be the
wrong estimand for a counts-summed target. the weights are the sim's observed num_tests (survey
design, identical for every parameter row).
"""
import numpy as np

N_DAYS = 147
N_STRATA = 6
WK = 7
N_WEEKS = N_DAYS // WK           # 21
N_TARGETS = N_WEEKS * N_STRATA   # 126
assert N_WEEKS * WK == N_DAYS, "147 must be exactly 21 weeks of 7 days"


def _as_day_stratum(v):
    """(882,) day-major/stratum-minor or (147,6) -> (147,6) float64."""
    a = np.asarray(v, dtype=np.float64)
    if a.shape == (N_DAYS, N_STRATA):
        return a
    if a.shape == (N_DAYS * N_STRATA,):
        return a.reshape(N_DAYS, N_STRATA)
    raise ValueError(f"expected (882,) or (147,6), got {a.shape}")


def target_names():
    """126 names, week-major stratum-minor — the flatten() order."""
    return [f"prev_w{w:02d}_s{s}" for w in range(N_WEEKS) for s in range(N_STRATA)]


def weekly_counts(pos, tests):
    """observed path. returns posw, tstw (each (21,6)) = counts summed within week."""
    p = _as_day_stratum(pos).reshape(N_WEEKS, WK, N_STRATA).sum(axis=1)
    n = _as_day_stratum(tests).reshape(N_WEEKS, WK, N_STRATA).sum(axis=1)
    return p, n


def weekly_tests_weighted(prev, tests):
    """model path. num_tests-weighted weekly mean of daily model prevalence -> (21,6).
    denominator is the summed weekly tests, so it equals the observed weekly N_week
    exactly (asserted in the smoke): same grid on both sides."""
    pr = _as_day_stratum(prev).reshape(N_WEEKS, WK, N_STRATA)
    tw = _as_day_stratum(tests).reshape(N_WEEKS, WK, N_STRATA)
    num = (pr * tw).sum(axis=1)
    den = tw.sum(axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def flatten(arr21x6):
    """(21,6) -> (126,) in target_names() order (week-major, stratum-minor)."""
    a = np.asarray(arr21x6)
    assert a.shape == (N_WEEKS, N_STRATA), a.shape
    return a.ravel()  # C-order == week-major, stratum-minor
