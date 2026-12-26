#!/usr/bin/env python3 -u
"""Tests for ClearSky transformer."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ciaran-g"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_solar
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.clear_sky import ClearSky

output_chk = [0.0, 0.0, 0.901, 0.739, 0.618, 0.0]


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_vals():
    """Tests clear sky trafo with and without missing values and period index."""
    y = load_solar(api_version=None)
    # only take every 4H for quickness
    y = y.asfreq("4h")
    cs_model = ClearSky()
    y_trafo = cs_model.fit_transform(y)

    msg = "ClearSky not transforming values consistently with stored values."
    assert np.all(output_chk == y_trafo[0:6].round(3).tolist()), msg

    y_missing = y.copy()
    y_missing.iloc[6:12] = np.nan
    cs_model_missing = ClearSky()
    y_trafo_missing = cs_model_missing.fit_transform(y_missing)

    msg = "ClearSky transformer not returning correct number of values."
    assert y.count() == y_trafo.count(), msg
    assert y_missing.count() == y_trafo_missing.count(), msg

    y_period = y.copy()
    y_period.index = y_period.index.to_period()
    cs_model_period = ClearSky()
    y_trafo_period = cs_model_period.fit_transform(y_period)

    msg = "PeriodIndex and DatetimeIndex returning different values"
    assert np.all(y_trafo_period.values == y_trafo.values), msg


def _clearskypower_reference(y, q, tod_i, doy_i, tod_vec, doy_vec, bw_tod, bw_doy):
    """Compute clear sky power at one grid point, original implementation.

    Copy of the implementation before the speed-up in issue #11375.
    """
    from scipy.stats import vonmises
    from statsmodels.stats.weightstats import DescrStatsW

    wts_tod = vonmises.pdf(
        x=tod_i * 2 * np.pi / 24, kappa=bw_tod, loc=tod_vec * 2 * np.pi / 24
    )
    wts_doy = vonmises.pdf(
        x=doy_i * 2 * np.pi / 365.25, kappa=bw_doy, loc=doy_vec * 2 * np.pi / 365.25
    )

    wts = wts_doy * wts_tod
    wts = wts / wts.sum()

    csp = DescrStatsW(y, weights=wts).quantile(probs=q).values[0]

    return csp


def _make_series(case):
    """Make 100 days of 6-hourly data, for comparison with the reference."""
    rng = np.random.default_rng(42)
    index = pd.date_range("2021-01-01", periods=400, freq="6h")
    y = pd.Series(rng.uniform(size=400), index=index)

    if case == "missing":
        y[rng.uniform(size=400) < 0.2] = np.nan
    elif case == "tied":
        y = y.round(1)
    elif case == "tied_missing":
        y = y.round(1)
        y[rng.uniform(size=400) < 0.2] = np.nan
    elif case == "integer":
        y = (10 * y).astype("int64")
    elif case == "period":
        y.index = y.index.to_period()
    return y


def _assert_equals_reference(y, **params):
    """Check fitted values against the reference, on every 15th day of the grid."""
    cs_model = ClearSky(**params).fit(y)
    csp = cs_model.clearskypower

    assert len(csp) == 366 * 4
    assert csp.index.names == ["yday", "tod"]
    assert csp.index.is_monotonic_increasing

    csp = csp[csp.index.get_level_values("yday") % 15 == 1]
    tod_vec = pd.Series(y.index.hour, index=y.index, dtype="float64")
    doy_vec = pd.Series(y.index.day_of_year, index=y.index)
    expected = [
        _clearskypower_reference(
            y=y,
            q=cs_model.quantile_prob,
            tod_i=tod_i,
            doy_i=doy_i,
            tod_vec=tod_vec,
            doy_vec=doy_vec,
            bw_tod=cs_model.bw_diurnal,
            bw_doy=cs_model.bw_annual,
        )
        for doy_i, tod_i in csp.index
    ]
    # exact comparison is intended, the speed-up should not change any value
    np.testing.assert_array_equal(csp.to_numpy(), expected)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("quantile_prob", [0.5, 0.95])
@pytest.mark.parametrize(
    "case", ["plain", "missing", "tied", "tied_missing", "integer", "period"]
)
def test_clearsky_fit_equals_reference(case, quantile_prob):
    """Tests that fit gives exactly the values of the original implementation."""
    _assert_equals_reference(_make_series(case), quantile_prob=quantile_prob)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("dtype", ["float64", "int64"])
def test_clearsky_fit_equals_reference_exact_hit(dtype):
    """Tests the case where the quantile falls exactly between two values.

    Zero bandwidths give equal weights, so half of the weight is on each value.
    """
    y = _make_series("plain")
    y[:] = np.arange(len(y)) % 2
    y = y.astype(dtype)
    _assert_equals_reference(y, quantile_prob=0.5, bw_diurnal=0, bw_annual=0)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_fit_all_missing():
    """Tests that fit raises if there are no values, as it did originally."""
    y = _make_series("plain") * np.nan
    with pytest.raises(IndexError):
        ClearSky().fit(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("backend", ["loky", "threading"])
def test_clearsky_fit_parallel(backend):
    """Tests that n_jobs and backend do not change the result."""
    y = _make_series("tied_missing")
    expected = ClearSky().fit(y).clearskypower
    result = ClearSky(n_jobs=2, backend=backend).fit(y).clearskypower
    pd.testing.assert_series_equal(result, expected, check_exact=True)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_range_exception():
    """Tests clear sky trafo exception with range index."""
    y = load_solar(api_version=None)

    # range index should not work
    y = y.reset_index(drop=True)
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_nofreq_exception():
    """Tests clear sky trafo exception with no set/inferable freq in index."""
    y = load_solar(api_version=None)

    # no set or inferable frequency should not work
    y = y.drop(pd.to_datetime("2021-05-01 00:30:00", utc=True))
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_grdaily_exception():
    """Tests clear sky trafo exception with greater than daily freq in index."""
    y = load_solar(api_version=None)

    # gr daily frequency should not work
    y = y.asfreq("2D")
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)
