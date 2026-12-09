####################################################################################################################
# Tests for built-in estimating equations -- basic
####################################################################################################################

import numpy as np
import numpy.testing as npt
import pytest
from scipy.stats import gmean

from delicatessen import MEstimator
from delicatessen.estimating_equations import (ee_mean, ee_mean_variance, ee_mean_robust, ee_mean_geometric,
                                               ee_meta_random, ee_auc)


class TestEstimatingEquationsBase:

    @pytest.fixture
    def y(self):
        return np.array([5, 1, 2, 4, 2, 4, 5, 7, 11, 1, 6, 3, 4, 6])

    @pytest.fixture
    def yr(self):
        return np.array([-10, -1, 2, 3, -2, 0, 3, 5, 12])

    def test_mean(self, y):
        def psi1(theta):
            return y - theta

        mcee = MEstimator(psi1, init=[0, ])
        mcee.estimate()

        def psi2(theta):
            return ee_mean(theta, y=y)

        mpee = MEstimator(psi2, init=[0, ])
        mpee.estimate()

        # Checking mean estimate
        npt.assert_allclose(mcee.theta, mpee.theta, atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mcee.asymptotic_variance, mpee.asymptotic_variance, atol=1e-6)

    def test_mean_weighted(self):
        y1 = [1, 2, 3, 4]
        w1 = [4, 3, 2, 1]
        y2 = [1, 1, 1, 1, 2, 2, 2, 3, 3, 4]

        def psi1(theta):
            return ee_mean(theta=theta, y=y1, weights=w1)

        def psi2(theta):
            return ee_mean(theta=theta, y=y2, weights=None)

        estr1 = MEstimator(psi1, init=[0, ])
        estr1.estimate(deriv_method='exact')

        estr2 = MEstimator(psi2, init=[0, ])
        estr2.estimate()

        # Checking mean estimate
        npt.assert_allclose(estr1.theta, estr2.theta, atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr1.variance, [[0.24, ], ], atol=1e-6)

    def test_mean_robust(self, yr):
        def byhand(theta):
            k = 6
            ee_rm = np.array(yr) - theta
            ee_rm = np.where(ee_rm > k, k, ee_rm)
            ee_rm = np.where(ee_rm < -k, -k, ee_rm)
            return ee_rm

        ref = MEstimator(byhand, init=[0, ])
        ref.estimate()

        def psi(theta):
            return ee_mean_robust(theta=theta, y=yr, k=6)

        mestimator = MEstimator(psi, init=[0, ])
        mestimator.estimate()

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta[0], ref.theta[0], atol=1e-9)

    def test_mean_variance(self, y):
        def psi1(theta):
            return y - theta[0], (y - theta[0]) ** 2 - theta[1]

        mcee = MEstimator(psi1, init=[0, 0, ])
        mcee.estimate()

        def psi2(theta):
            return ee_mean_variance(theta=theta, y=y)

        mpee = MEstimator(psi2, init=[0, 0, ])
        mpee.estimate()

        # Checking mean estimate
        npt.assert_allclose(mcee.theta, mpee.theta, atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mcee.asymptotic_variance, mpee.asymptotic_variance, atol=1e-6)

    def test_mean_geometric(self, y):
        def psi(theta):
            return ee_mean_geometric(theta, y=y, weights=None, log_theta=True)

        estr = MEstimator(psi, init=[2, ])
        estr.estimate()
        mu_deli = estr.theta

        mu_scipy = gmean(y)

        # Checking mean estimate
        npt.assert_allclose(mu_deli, mu_scipy)

    def test_mean_geometric_weighted(self, y):
        weights = np.array([1, 1, 2, 1, 2, 1, 5, 1, 1, 1, 1, 3, 1, 1])

        def psi(theta):
            return ee_mean_geometric(theta, y=y, weights=weights, log_theta=True)

        estr = MEstimator(psi, init=[2, ])
        estr.estimate()
        mu_deli = estr.theta

        mu_scipy = gmean(y, weights=weights)

        # Checking mean estimate
        npt.assert_allclose(mu_deli, mu_scipy)

    def test_mean_geometric_log(self, y):
        def psi(theta):
            return ee_mean_geometric(theta, y=y, weights=None, log_theta=False)

        estr = MEstimator(psi, init=[0, ])
        estr.estimate()
        mu_deli = np.exp(estr.theta)

        mu_scipy = gmean(y)

        # Checking mean estimate
        npt.assert_allclose(mu_deli, mu_scipy)

    def test_meta_random(self):
        point = [-0.889, -1.585, -1.348, -1.442, -0.218, -0.786, -1.621, 0.0120, -0.469, -1.371, -0.339, 0.446, -0.017]
        var = [0.326, 0.195, 0.415, 0.020, 0.051, 0.007, 0.223, 0.004, 0.056, 0.073, 0.012, 0.533, 0.071]

        def psi(theta):
            return ee_meta_random(theta=theta, point_est=point, var_est=var)

        # Optimization procedure
        estr = MEstimator(psi, init=[-0.4, 0.1])
        estr.estimate()

        # External references (computed using R)
        comparison_theta = [-0.7147179, 0.3181283]
        # R code used to check against
        # library(metafor)
        # yi = c(-0.889, -1.585, -1.348, -1.442, -0.218, -0.786, -1.621, 0.0120, -0.469,
        #        -1.371, -0.339, 0.446, -0.017)
        # vi = c(0.326, 0.195, 0.415, 0.020, 0.051, 0.007, 0.223, 0.004, 0.056,
        #        0.073, 0.012, 0.533, 0.071)
        # res <- rma(yi, vi, measure = "RR", method='EB')
        # res$beta
        # res$tau2

        # Checking mean estimate
        npt.assert_allclose(estr.theta[0], comparison_theta[0], atol=1e-5)
        npt.assert_allclose(np.exp(estr.theta[1]), comparison_theta[1], atol=1e-5)

    def test_auc_error_sort(self):
        x = [-1, 0, 2, 1]
        y = [0, 1, 0.5, -3]

        # Estimating function
        with pytest.raises(ValueError, match="sorted in ascending order"):
            ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='left')

    def test_auc_error_length(self):
        with pytest.raises(ValueError, match="were expected from the other data inputs"):
            x = [-1, 0, 1]
            y = [0, 1, 0.5, -3]
            ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='left')

        with pytest.raises(ValueError, match="were expected from the other data inputs"):
            x = [-1, 0, 1, 2]
            y = [0, 1, 0.5]
            ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='left')

    def test_auc_lhs_first_jump(self):
        x = [0, 1]
        y = [0, 0.5]

        # Estimating function
        auc = ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='left')

        # Checking these match
        npt.assert_allclose(auc[0], 0, atol=1e-8)

    def test_auc_rhs_first_jump(self):
        x = [0, 1]
        y = [0, 0.5]

        # Estimating function
        auc = ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='right')

        # Checking these match
        npt.assert_allclose(auc[0], 0.5, atol=1e-8)

    def test_auc_trpz_first_jump(self):
        x = [0, 1]
        y = [0, 0.5]

        # Estimating function
        auc = ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='trapezoid')

        # Checking these match
        npt.assert_allclose(auc[0], 0.25, atol=1e-8)

    def test_auc_lhs(self):
        x = [-0.5, 1, 3, 5, 7, 10]
        y = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        # By-hand
        area = ((1.5 * 0) +   # (1+0.5) * 0
                (2 * 0.1) +   # (3-1) * 0.1
                (2 * -0.1) +  # (5-3) * -0.1
                (2 * 0.2) +   # (7-5) * 0.2
                (3 * 0.3))    # (10-7) * 0.3

        # Estimating function
        auc = ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='left')

        # Checking these match
        npt.assert_allclose(auc[0], area, atol=1e-8)

    def test_auc_rhs(self):
        x = [-0.5, 1, 3, 5, 7, 10]
        y = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        # By-hand
        area = ((1.5 * 0.1) +   # (1+0.5) * 0.1
                (2 * -0.1) +    # (3-1) * -0.1
                (2 * 0.2) +     # (5-3) * 0.2
                (2 * 0.3) +     # (7-5) * 0.3
                (3 * -0.4))     # (10-7) * -0.4

        # Estimating function
        auc = ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='right')

        # Checking these match
        npt.assert_allclose(auc[0], area, atol=1e-8)

    def test_auc_trpz(self):
        x = [-0.5, 1, 3, 5, 7, 10]
        y = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        # By-hand
        area = ((1.5 * 0.05) +   # (1+0.5) * (0.1 + 0)/2
                (2 * 0.) +       # (3-1) * (-0.1 + 0.1)/2
                (2 * 0.05) +     # (5-3) * (0.2 - 0.1)/2
                (2 * 0.25) +     # (7-5) * (0.3 + 0.2)/2
                (3 * -0.05))     # (10-7) * (0.3 - 0.4)/2

        # Estimating function
        auc = ee_auc(theta=[0, ], x_vals=x, y_vals=y, n_obs=1, method='trapezoid')

        # Checking these match
        npt.assert_allclose(auc[0], area, atol=1e-8)
