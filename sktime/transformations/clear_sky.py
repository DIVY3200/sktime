# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Clear sky transformer for solar time-series."""

__author__ = ["ciaran-g"]

import numpy as np
import pandas as pd

from sktime.transformations.base import BaseTransformer

# todo: update function?
# todo: clock changes, time-zone aware index, milliseconds?

# maximum number of weights processed at once, per job
# bounds memory use, and is small enough to stay in CPU cache, larger is slower
_MAX_CHUNK_ELEMENTS = 2**16


class ClearSky(BaseTransformer):
    """Clear sky transformer for solar data.

    This is a transformation which converts a time series from it's original
    domain into a percentage domain. The numerator at each time step in the
    transformation is the input values, the denominator is a weighted
    quantile of the time series for that particular time step. In the example
    of solar power transformations, the denominator is an approximation of the
    clear sky power, and the output of the transformation is the clearness index.

    The clear sky power, i.e. the denominator, is calculated on a grid containing
    each unique combination of time-of-day and day-of-year. The spacing of the
    grid depends on the frequency of the input data.

    The weights are defined using von-mises kernels with bandwidths chosen by the
    user.

    This transformation can be inaccurate at low values, in the solar example during
    early morning and late evening. Therefore, clear sky values below a threshold can
    be fixed to zero in the transformed domain. Denominator values of zero are set
    to zero in the transformed domain by default.

    This transformer is based on the work detailed in [1]_.

    Parameters
    ----------
    quantile_prob : float, default=0.95
        The probability level used to calculate the weighted quantile
    bw_diurnal : float, default=100
        The bandwidth of the diurnal kernel. This is the kappa value of the
        von mises kernel for time of day.
    bw_annual : float, default=10
        The bandwidth of the annual kernel. This is the kappa value of the
        von mises kernel for day of year.
    min_thresh : float, default=0
        The threshold of the clear sky power below which values are
        set to zero in the transformed domain.
    n_jobs : int or None, default=None
        Number of jobs to run in parallel.
        None means 1 unless in a joblib.parallel_backend context.
        -1 means using all processors.
    backend : str, default="loky"
        Specify the parallelisation backend implementation in joblib, where
        "loky" is used by default.

    References
    ----------
    .. [1] https://doi.org/10.1016/j.solener.2009.05.016

    Examples
    --------
    >>> from sktime.transformations.clear_sky import ClearSky  # doctest: +SKIP
    >>> from sktime.datasets import load_solar  # doctest: +SKIP
    >>> y = load_solar()  # doctest: +SKIP
    >>> transformer = ClearSky()  # doctest: +SKIP
    >>> # takes ~1min
    >>> y_trafo = transformer.fit_transform(y)  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ciaran-g"],
        "maintainers": ["ciaran-g"],
        "python_dependencies": ["statsmodels", "joblib", "scipy"],
        # estimator type
        # --------------
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:transform-labels": "None",
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "capability:inverse_transform": True,  # can the transformer inverse transform?
        "capability:multivariate": False,  # can the transformer handle multivariate X?
        "X_inner_mtype": [
            "pd.Series",
        ],  # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # which mtypes do _fit/_predict support for y?
        "requires_y": False,  # does y need to be passed in fit?
        "enforce_index_type": [
            pd.DatetimeIndex,
            pd.PeriodIndex,
        ],  # index type that needs to be enforced in X/y
        "fit_is_empty": False,  # is fit empty and can be skipped? Yes = True
        "X-y-must-have-same-index": False,  # can estimator handle different X/y index?
        "transform-returns-same-time-index": True,
        "skip-inverse-transform": False,  # is inverse-transform skipped when called?
        "capability:unequal_length": False,
        "capability:unequal_length:removes": True,  # ?
        "capability:missing_values": False,
        "capability:missing_values:removes": True,
        "capability:categorical_in_X": False,
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_categorical_y_raises_error"],
        # skip due to mismatch of index, not estimator but test issue, see issue #8828
    }

    def __init__(
        self,
        quantile_prob=0.95,
        bw_diurnal=100,
        bw_annual=10,
        min_thresh=0,
        n_jobs=None,
        backend="loky",
    ):
        self.quantile_prob = quantile_prob
        self.bw_diurnal = bw_diurnal
        self.bw_annual = bw_annual
        self.min_thresh = min_thresh
        self.n_jobs = n_jobs
        self.backend = backend

        super().__init__()

    def _fit(self, X, y=None):
        """Fit transformer to X and y.

        private _fit containing the core logic, called from fit

        Parameters
        ----------
        X : Series of pd.DataFrame
            Data used to estimate the clear sky power.
        y : Ignored argument for interface compatibility.

        Returns
        -------
        self: reference to self
        """
        from joblib import Parallel, delayed

        # check that the data is formatted correctly etc
        self.freq = _check_index(X)
        # now get grid of model
        df = pd.DataFrame(index=X.index)
        df["yday"] = df.index.dayofyear
        df["tod"] = df.index.hour + df.index.minute / 60 + df.index.second / 60

        # set up smoothing grid
        tod = pd.timedelta_range(start="0min", end="1D", freq=self.freq)[:-1]
        tod = [(x.total_seconds() / (60 * 60)) for x in tod.to_pytimedelta()]
        yday = pd.RangeIndex(start=1, stop=367)
        indx = pd.MultiIndex.from_product([yday, tod], names=["yday", "tod"])

        # kernel weights repeat, compute once per unique day-of-year and time-of-day
        yday_unique, yday_codes = np.unique(df["yday"], return_inverse=True)
        tod_unique, tod_codes = np.unique(df["tod"], return_inverse=True)
        wts_yday = np.stack(
            [_vonmises_weights(d, yday_unique, 365.25, self.bw_annual) for d in yday]
        )

        # sort X once, codes are the ranks of the distinct values, -1 if missing
        value_codes, values = pd.factorize(np.asarray(X), sort=True)

        # calculate the csp, one job per time-of-day
        parallel = Parallel(n_jobs=self.n_jobs, backend=self.backend)
        csp = parallel(
            delayed(_clearskypower)(
                q=self.quantile_prob,
                tod_i=tod_i,
                bw_tod=self.bw_diurnal,
                tod_unique=tod_unique,
                tod_codes=tod_codes,
                wts_doy=wts_yday,
                doy_codes=yday_codes,
                values=values,
                value_codes=value_codes,
            )
            for tod_i in tod
        )
        # rows are time-of-day, transpose to match the order of the grid
        csp = pd.Series(np.stack(csp).T.ravel(), index=indx, dtype="float64")
        self.clearskypower = csp.sort_index()

        return self

    def _transform(self, X, y=None):
        """Transform X and return a transformed version.

        private _transform containing core logic, called from transform

        Parameters
        ----------
        X : Series of pd.DataFrame
            Data used to be transformed.
        y : Ignored argument for interface compatibility.

        Returns
        -------
        X_trafo : transformed version of X
        """
        _freq_ind = _check_index(X)
        if self.freq != _freq_ind:
            raise ValueError(
                """
                Change in frequency detected from original input. Make sure
                X is the same frequency as used in .fit().
                """
            )
        # get required seasonal index
        yday = X.index.dayofyear
        tod = X.index.hour + X.index.minute / 60 + X.index.second / 60
        indx_seasonal = pd.MultiIndex.from_arrays([yday, tod], names=["yday", "tod"])

        # look up values and overwrite index
        csp = self.clearskypower[indx_seasonal].copy()
        csp.index = X.index
        X_trafo = X / csp

        # threshold for small morning/evening values
        X_trafo[(csp <= self.min_thresh) & (X.notnull())] = 0

        return X_trafo

    def _inverse_transform(self, X, y=None):
        """Inverse transform, inverse operation to transform.

        private _inverse_transform containing core logic, called from
        inverse_transform

        Parameters
        ----------
        X : Series of pd.DataFrame
            Data used to be inversed transformed.
        y : Ignored argument for interface compatibility.

        Returns
        -------
        X_trafo : inverse transformed version of X
        """
        _freq_ind = _check_index(X)
        if self.freq != _freq_ind:
            raise ValueError(
                """
                Change in frequency detected from original input. Make sure
                X is the same frequency as used in .fit().
                """
            )
        yday = X.index.dayofyear
        tod = X.index.hour + X.index.minute / 60 + X.index.second / 60
        indx_seasonal = pd.MultiIndex.from_arrays([yday, tod], names=["yday", "tod"])

        # look up values and overwrite index
        csp = self.clearskypower[indx_seasonal].copy()
        csp.index = X.index
        X_trafo = X * csp

        return X_trafo

    def _get_fitted_params(self):
        """Get fitted parameters.

        Returns
        -------
        fitted_params : dict
        """
        params = {"clearskypower": self.clearskypower}

        return params

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            There are currently no reserved values for transformers.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``
        """
        params1 = {
            "quantile_prob": 0.95,
            "bw_diurnal": 100,
            "bw_annual": 10,
            "min_thresh": None,
        }

        params2 = {
            "quantile_prob": 0.50,
            "bw_diurnal": 50,
            "bw_annual": 5,
            "min_thresh": 0.1,
        }

        return [params1, params2]


def _vonmises_weights(x, loc, period, kappa):
    """Evaluate the von Mises kernel centred at each of loc, at the point x.

    Parameters
    ----------
    x : float, point of interest
    loc : 1D np.ndarray, kernel centres, in the same unit as x
    period : float, length of one cycle, in the same unit as x
    kappa : float, bandwidth of the kernel

    Returns
    -------
    1D np.ndarray of same length as loc
    """
    from scipy.stats import vonmises

    return vonmises.pdf(
        x=x * 2 * np.pi / period, kappa=kappa, loc=loc * 2 * np.pi / period
    )


def _clearskypower(
    q,
    tod_i,
    bw_tod,
    tod_unique,
    tod_codes,
    wts_doy,
    doy_codes,
    values,
    value_codes,
):
    """Estimate the clear sky power at one time-of-day, for all days-of-year.

    Gives the same result as calling ``DescrStatsW(y, weights).quantile(q)`` from
    ``statsmodels`` for each day-of-year, but sorts y only once.

    Missing values in y count towards the normalisation of the weights,
    and are ignored otherwise.

    Parameters
    ----------
    q : Probability level used for the quantile
    tod_i : time-of-day of interest in hours
    bw_tod : Kappa value used for defining weights for time-of-day
    tod_unique : unique times-of-day in the index of y
    tod_codes : position in tod_unique, for each element of y
    wts_doy : 2D array of day-of-year weights, rows are days-of-year of interest,
        columns are the unique days-of-year in the index of y
    doy_codes : column of wts_doy, for each element of y
    values : sorted distinct non-missing values of y
    value_codes : position in values, for each element of y, -1 if missing

    Returns
    -------
    csp : 1D np.ndarray
        The clear sky power at tod_i, for each row of wts_doy
    """
    wts_tod = _vonmises_weights(tod_i, tod_unique, 24, bw_tod)[tod_codes]
    ties = pd.Categorical.from_codes(value_codes, categories=range(len(values)))

    # handle several days at once for speed, but limit memory use for long series
    n_days = len(wts_doy)
    chunk = max(1, _MAX_CHUNK_ELEMENTS // len(value_codes))

    csp = np.empty(n_days)
    for start in range(0, n_days, chunk):
        wts = wts_doy[start : start + chunk][:, doy_codes] * wts_tod
        # row by row, as wts.sum(axis=1) is not guaranteed to round identically
        wts = wts / np.array([w.sum() for w in wts])[:, None]

        # sum weights over tied values. pandas uses compensated summation here,
        # which e.g. np.bincount does not, so results would differ by rounding
        wts = pd.DataFrame(wts.T).groupby(ties, observed=False).sum().to_numpy()

        for i, cum_wts in enumerate(np.cumsum(wts, axis=0).T, start=start):
            target = q * cum_wts[-1]
            ix = np.searchsorted(cum_wts, target)
            res = values[ix : ix + 1].copy()
            # exact hit, average with the next value. Assigning into the array
            # casts back to the dtype of y, e.g. truncates for integers
            if ix < len(values) - 1 and np.abs(target - cum_wts[ix]) < 1e-10:
                res[0] = (values[ix] + values[ix + 1]) / 2
            csp[i] = res[0]

    return csp


def _check_index(X):
    """Check input value frequency is set and we have the correct index.

    Parameters
    ----------
    X : Series or pd.DataFrame
        Data used to be inversed transformed.

    Raises
    ------
    ValueError : Input index must be class pd.DatetimeIndex or pd.PeriodIndex.
    ValueError : Input index frequency cannot be inferred and is not set.
    ValueError : Frequency of data not suitable for transformer as is.

    Returns
    -------
    freq_ind : str or None
        Frequency of data in string format
    """
    if not (isinstance(X.index, pd.DatetimeIndex)) | (
        isinstance(X.index, pd.PeriodIndex)
    ):
        raise ValueError(
            "Input index must be class pd.DatetimeIndex or pd.PeriodIndex."
        )
    # check that it has a frequency, if not infer
    freq_ind = X.index.freq
    if freq_ind is None:
        freq_ind = pd.infer_freq(X.index)
        if freq_ind is None:
            raise ValueError("Input index frequency cannot be inferred and is not set.")

    tod = pd.timedelta_range(start="0min", end="1D", freq=freq_ind)
    # check frequency of tod
    # compare as Timedelta, pandas 3 cannot compare Day with other offsets
    freq_td = (pd.Timestamp(0) + tod.freq) - pd.Timestamp(0)
    if (freq_td > pd.Timedelta(days=1)) | (freq_td < pd.Timedelta(seconds=1)):
        raise ValueError(
            """
            Transformer intended to be used with input frequency of greater than
            or equal to one day and with a frequency of less or equal to than
            1 second. Contributions welcome on adapting for these use cases.
            """
        )
    return freq_ind
