import functools

import pytest
import numpy as np
import numpy.testing as npt

from delicatessen import MEstimator, GMMEstimator
from delicatessen.sandwich import compute_sandwich, compute_bread, compute_meat

y = np.array([1., 2., 4., 1., 2., 3.])


def psi_theta(theta):
    return y - theta[0]


def psi_wrong_name(params):
    return y - params[0]


def psi_kwargs_only(**kwargs):
    return y - kwargs['theta'][0]


def psi_theta_and_kwargs(theta, **kwargs):
    return y - theta[0]


def psi_keyword_only(*, theta):
    return y - theta[0]


def psi_positional_only(theta, /):
    return y - theta[0]


def psi_theta_and_data(theta, data):
    return data - theta[0]


def psi_theta_not_first(data, theta):
    return data - theta[0]


def decorator_with_wraps(func):
    @functools.wraps(func)
    def inner(*args, **kwargs):
        return func(*args, **kwargs)

    return inner


def decorator_without_wraps(func):
    def inner(*args, **kwargs):
        return func(*args, **kwargs)

    return inner


def psi_never_call(params):
    raise RuntimeError("stacked_equations should not be called when its arguments are invalid")


class TestCheckValidPsi:

    @pytest.mark.parametrize("estimator", [MEstimator, GMMEstimator], ids=["MEstimator", "GMMEstimator"])
    def test_error_raised_at_construction(self, estimator):
        # Error is raised by the constructor, before estimate() and before stacked_equations is ever called
        with pytest.raises(TypeError, match="must have an argument named `theta`"):
            estimator(psi_never_call, init=[0., ])

    @pytest.mark.parametrize("estimator", [MEstimator, GMMEstimator], ids=["MEstimator", "GMMEstimator"])
    def test_error_not_callable(self, estimator):
        with pytest.raises(TypeError, match="must be a function"):
            estimator([1, 2], init=[0., ])

    @pytest.mark.parametrize("estimator", [MEstimator, GMMEstimator], ids=["MEstimator", "GMMEstimator"])
    @pytest.mark.parametrize("func", [psi_theta, psi_keyword_only, decorator_with_wraps(psi_theta),
                                      functools.partial(psi_theta_not_first, y)],
                             ids=["def", "keyword_only", "decorator_with_wraps", "theta_not_first"])
    def test_valid_functions_estimate(self, estimator, func):
        estr = estimator(func, init=[0., ])
        estr.estimate()
        npt.assert_allclose(estr.theta, [np.mean(y), ], atol=1e-7)

    @pytest.mark.parametrize("function", [compute_sandwich, compute_meat], ids=["compute_sandwich", "compute_meat"])
    def test_error_sandwich_functions(self, function):
        with pytest.raises(TypeError, match="must have an argument named `theta`"):
            function(psi_never_call, theta=[2., ])

    def test_error_compute_bread(self):
        with pytest.raises(TypeError, match="must have an argument named `theta`"):
            compute_bread(psi_never_call, theta=[2., ], deriv_method='approx')