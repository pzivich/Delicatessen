####################################################################################################################
# Tests for built-in estimating equations -- survival
####################################################################################################################

import pytest
import numpy as np
import numpy.testing as npt
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import ExponentialFitter, WeibullFitter, WeibullAFTFitter

from delicatessen import MEstimator
from delicatessen.estimating_equations import ee_survival_model, ee_aft, ee_piecewise_exp, ee_plogit, ee_rmst


class TestEstimatingEquationsSurvParam:

    @pytest.fixture
    def data_s(self):
        times = np.array([1, 2, 3, 4, 5, 1, 1, 2, 2.5, 3, 4, 5])
        event = np.array([1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0])
        return times, event

    def test_survival_model_error1(self, data_s):
        times, events = data_s
        events[0] = 10

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events, distribution='exponential')

        estr = MEstimator(psi, init=[0.1])
        with pytest.raises(ValueError, match="non-missing event indicator"):
            estr.estimate()

    def test_survival_model_error2(self, data_s):
        times, events = data_s
        times[0] = -3

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events, distribution='exponential')

        estr = MEstimator(psi, init=[0.1])
        with pytest.raises(ValueError, match="non-missing observed times"):
            estr.estimate()

    def test_survival_model_exponential(self, data_s):
        times, events = data_s

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events, distribution='exponential')

        estr = MEstimator(psi, init=[1.])
        estr.estimate(solver="lm")

        exf = ExponentialFitter()
        exf.fit(times, events)
        results = np.asarray(exf.summary[['coef', 'se(coef)', 'coef lower 95%', 'coef upper 95%']])

        # Checking mean estimate
        npt.assert_allclose(1 / estr.theta[0],
                            np.asarray(results[0, 0]),
                            atol=1e-5)

        # No robust variance for lifeline's ExponentialFitter, so not checking against
        # Checking variance estimates
        # npt.assert_allclose(np.sqrt(np.diag(mestimator.variance)),
        #                     np.asarray(results[0, 1]),
        #                     atol=1e-6)
        # Checking confidence interval estimates
        # npt.assert_allclose(mestimator.confidence_intervals(),
        #                     np.asarray(results[0, 2:]),
        #                     atol=1e-5)

    def test_survival_model_weibull(self, data_s):
        times, events = data_s

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events, distribution='weibull')

        estr = MEstimator(psi, init=[1., 1.])
        estr.estimate(solver="lm")

        # Lifelines Weibull model as comparison
        wbf = WeibullFitter()
        wbf.fit(times, events)
        results = np.asarray(wbf.summary[['coef', 'se(coef)', 'coef lower 95%', 'coef upper 95%']])

        # Checking mean estimate
        npt.assert_allclose([(1 / estr.theta[0])**(1/estr.theta[1]), estr.theta[1]],
                            np.asarray(results[:, 0]),
                            atol=1e-4)

        # No robust variance for lifeline's WeibullFitter, so not checking against
        # Checking variance estimates
        # npt.assert_allclose(np.sqrt(np.diag(mestimator.variance)),
        #                     np.asarray(results[0, 1]),
        #                     atol=1e-6)

        # Checking confidence interval estimates
        # npt.assert_allclose(mestimator.confidence_intervals(),
        #                     np.asarray(results[0, 2:]),
        #                     atol=1e-5)

    def test_survival_model_gompertz(self, data_s):
        # R code
        # library(flexsurv)
        # times = c(1, 2, 3, 4, 5, 1, 1, 2, 2.5, 3, 4, 5)
        # event = c(1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0)
        # fit <- flexsurv::flexsurvreg(Surv(times, event) ~ 1, dist = "gompertz")
        # exp(fit$coefficients['rate'])  # 0.02600121
        # fit$coefficients['shape']      # 0.7871837
        comparison_theta = np.asarray([0.02600120662398, 0.78718366977333])

        times, events = data_s

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events, distribution='gompertz')

        estr = MEstimator(psi, init=[0.01, 0.1])
        estr.estimate(solver="lm")

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

    def test_survival_model_weibull_weighted(self, data_s):
        times, events = data_s
        weights = [2, 1, 3, 2, 1, 1, 1, 3, 5, 2, 2, 1]

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events,
                                     distribution='weibull', weights=weights)

        estr = MEstimator(psi, init=[1., 1.])
        estr.estimate(solver="lm")

        # Lifelines Weibull model as comparison
        wbf = WeibullFitter()
        wbf.fit(times, events, weights=weights)
        results = np.asarray(wbf.summary[['coef', 'se(coef)', 'coef lower 95%', 'coef upper 95%']])

        # Checking mean estimate
        npt.assert_allclose([(1 / estr.theta[0])**(1/estr.theta[1]), estr.theta[1]],
                            np.asarray(results[:, 0]),
                            atol=1e-4)

        # No robust variance for lifeline's WeibullFitter, so not checking against
        # Checking variance estimates
        # npt.assert_allclose(np.sqrt(np.diag(mestimator.variance)),
        #                     np.asarray(results[0, 1]),
        #                     atol=1e-6)

        # Checking confidence interval estimates
        # npt.assert_allclose(mestimator.confidence_intervals(),
        #                     np.asarray(results[0, 2:]),
        #                     atol=1e-5)

    def test_survival_model_gompertz_weighted(self, data_s):
        # library(flexsurv)
        # times = c(1, 2, 3, 4, 5, 1, 1, 2, 2.5, 3, 4, 5)
        # event = c(1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0)
        # w = c(2, 1, 3, 2, 1, 1, 1, 3, 5, 2, 2, 1)
        # fit < - flexsurv::flexsurvreg(Surv(times, event)
        # ~ 1, dist = "gompertz", weights = w)
        # exp(fit$coefficients['rate'])  # 0.02769808
        # fit$coefficients['shape']  # 0.8454154
        comparison_theta = np.asarray([0.0276980816322343, 0.845415435568433])

        times, events = data_s
        weights = [2, 1, 3, 2, 1, 1, 1, 3, 5, 2, 2, 1]

        def psi(theta):
            return ee_survival_model(theta=theta, t=times, delta=events,
                                     distribution='gompertz', weights=weights)

        estr = MEstimator(psi, init=[0.01, 0.5])
        estr.estimate(solver="lm")

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-5)


class TestEstimatingEquationsAFT:

    @pytest.fixture
    def collett_bc(self):
        arr = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
               [23, 47, 69, 70, 71, 100, 101, 148, 181, 198, 208, 212, 224, 5, 8, 10, 13, 18, 24, 26, 26, 31, 35, 40,
                41, 48, 50, 59, 61, 68, 71, 76, 105, 107, 109, 113, 116, 118, 143, 154, 162, 188, 212, 217, 225],
               [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
                0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0]]
        d = pd.DataFrame()
        d['X'] = arr[0]
        d['time'] = arr[1]
        d['delta'] = arr[2]
        d['C'] = 1
        return d

    @pytest.fixture
    def data_sc(self):
        d = pd.DataFrame()
        d['X'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                  0, 0, 0, 0, 0, 0]
        d['W'] = [1, 2, 3, 1, -1, 1, -2, 1, 0, 1, -3, 1, 0, 1, -1, 3, 0, 2, 1, 1, -1, 2, -3, 2, -2, 0, 0,
                  1, 1, 2, 3, 0, 1, 0, -1]
        d['t'] = [1, 2, 3, 5, 1, 9, 10, 1, 3, 6, 8, 6, 9, 4, 3, 2, 1, 1, 5, 6, 7, 8, 3, 4, 4, 3, 2.1, 3,
                  5, 3, 2, 1, 3, 2, 10]
        d['delta'] = [1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0,
                      0, 1, 0, 1, 0, 1, 0]
        d['weight'] = [1, 2, 1, 0.1, 1, 1, 1, 3, 1, 1, 3, 1, 2, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 6,
                       1, 1, 1, 1, 2, 1, 4, 1]
        d['C'] = 1
        return d

    def test_aft_error1(self, collett_bc):
        d = collett_bc
        d.loc[0, 'delta'] = 10

        def psi(theta):
            return ee_aft(theta=theta, t=d['time'], delta=d['delta'], X=d[['C', 'X']], distribution='exponential')

        estr = MEstimator(psi, init=[2., 0.])
        with pytest.raises(ValueError, match="non-missing event indicator"):
            estr.estimate()

    def test_aft_error2(self, collett_bc):
        d = collett_bc
        d.loc[0, 'time'] = -3

        def psi(theta):
            return ee_aft(theta=theta, t=d['time'], delta=d['delta'], X=d[['C', 'X']], distribution='exponential')

        estr = MEstimator(psi, init=[2., 0.])
        with pytest.raises(ValueError, match="non-missing observed times"):
            estr.estimate()

    def test_aft_exponential(self, collett_bc):
        # R code
        # library(survival)
        # library(collett)
        # library(sandwich)
        # bcancer$stain = bcancer$stain - 1
        # bcancer$delta = bcancer$status
        # sr = survreg(Surv(time,delta)~stain, bcancer, dist='exponential')
        # sr$coefficients
        # sandwich(sr)
        comparison_theta = np.asarray([5.8003040, -0.9516276])
        comparison_var = np.asarray([[0.1855775, -0.1855775],
                                     [-0.1855775, 0.2473048]])

        d = collett_bc

        def psi(theta):
            return ee_aft(theta=theta, t=d['time'], delta=d['delta'], X=d[['C', 'X']], distribution='exponential')

        # M-estimator with built-in exponential AFT
        estr = MEstimator(psi, init=[2., 0.])
        estr.estimate(solver="lm")

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-7)

        # Checking variance estimate
        npt.assert_allclose(estr.variance, comparison_var, atol=1e-6)

    def test_aft_weibull(self, collett_bc):
        # R code
        # library(survival)
        # library(collett)
        # library(sandwich)
        # bcancer$stain = bcancer$stain - 1
        # bcancer$delta = bcancer$status
        # sr = survreg(Surv(time,delta)~stain, bcancer, dist='weibull')
        # sr$coefficients
        # sr$scale
        # sandwich(sr)
        comparison_theta = np.asarray([5.8543638, -0.9966647, np.log(1 / 1.066777)])
        comparison_var = np.asarray([[0.23281646, -0.2231509, -0.02183579],
                                     [-0.22315087, 0.2827840, 0.01221040],
                                     [-0.02183579, 0.0122104, 0.01580507]])

        d = collett_bc

        def psi(theta):
            return ee_aft(theta=theta, t=d['time'], delta=d['delta'], X=d[['C', 'X']], distribution='weibull')

        # M-estimator with built-in Weibull AFT
        estr = MEstimator(psi, init=[5., -.5, 0.])
        estr.estimate(solver="lm")

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

        # Checking variance estimate
        npt.assert_allclose(estr.variance, comparison_var, atol=1e-5)

    def test_aft_loglogistic(self, collett_bc):
        # R code
        # library(survival)
        # library(collett)
        # library(sandwich)
        # bcancer$stain = bcancer$stain - 1
        # bcancer$delta = bcancer$status
        # sr = survreg(Surv(time,delta)~stain, bcancer, dist='loglogistic')
        # sr$coefficients
        # sr$scale
        # sandwich(sr)
        comparison_theta = np.asarray([5.461100, -1.149056, np.log(1 / 0.8047005)])
        comparison_var = np.asarray([[0.19819085, -0.188012820, -0.017487829],
                                     [-0.18801282, 0.255164051, 0.003017458],
                                     [-0.01748783, 0.003017458, 0.021047226]])

        d = collett_bc

        def psi(theta):
            return ee_aft(theta=theta, t=d['time'], delta=d['delta'], X=d[['C', 'X']], distribution='log-logistic')

        # M-estimator with built-in log-logistic AFT
        estr = MEstimator(psi, init=[5., -.5, 0.])
        estr.estimate(solver="lm")

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

        # Checking variance estimate
        npt.assert_allclose(estr.variance, comparison_var, atol=1e-5)

    def test_aft_lognormal(self, collett_bc):
        # R code
        # library(survival)
        # library(collett)
        # library(sandwich)
        # bcancer$stain = bcancer$stain - 1
        # bcancer$delta = bcancer$status
        # sr = survreg(Surv(time,delta)~stain, bcancer, dist='lognormal')
        # sr$coefficients
        # sr$scale
        # sandwich(sr)
        comparison_theta = np.asarray([5.491726, -1.151172, np.log(1 / 1.359451)])
        comparison_var = np.asarray([[0.2027042, -0.187832061, -0.020758604],
                                     [-0.1878321, 0.247731353, 0.006169943],
                                     [-0.0207586, 0.006169943, 0.018085983]])

        d = collett_bc

        def psi(theta):
            return ee_aft(theta=theta, t=d['time'], delta=d['delta'], X=d[['C', 'X']], distribution='log-normal')

        # M-estimator with built-in log-normal AFT
        estr = MEstimator(psi, init=[5., -.5, 0.])
        estr.estimate(solver="lm")

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

        # Checking variance estimate
        npt.assert_allclose(estr.variance, comparison_var, atol=1e-5)

    def test_weighted_weibull_aft(self, data_sc):
        def psi(theta):
            return ee_aft(theta=theta, weights=data_sc['weight'],
                          t=data_sc['t'], delta=data_sc['delta'], X=data_sc[['C', 'X', 'W']], distribution='weibull')

        # M-estimator with built-in Weibull AFT
        mestimator = MEstimator(psi, init=[1., 0., 0., 0.6])
        mestimator.estimate(solver="lm")

        # Weibull AFT from lifelines for comparison
        waft = WeibullAFTFitter()
        waft.fit(data_sc[['X', 'W', 't', 'delta', 'weight']], 't', 'delta',
                 weights_col='weight', ancillary=False, robust=True)
        results = np.asarray(waft.summary[['coef', 'se(coef)', 'coef lower 95%', 'coef upper 95%']])
        results = results[[2, 1, 0, 3], :]

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(results[:, 0]),
                            atol=1e-5)

        # No variance check, since lifelines uses a different variance estimator


class TestEstimatingEquationsPWE:

    @pytest.fixture
    def data(self):
        d = pd.DataFrame()
        d['T'] = [1, 2, 3, 4, 5, 6, 7]
        d['D'] = [1, 0, 1, 1, 0, 1, 0]
        d['X'] = [1, 1, 0, 1, 0, 1, 1]
        d['Z'] = [1, 2, -1, 1, 0, 3, 2]
        d['W'] = [1, 3.4, 2, 1, 1, 3, 1]
        return d

    def test_pwe_error_maxt(self, data):
        with pytest.raises(ValueError, match="largest value provided"):
            ee_piecewise_exp(theta=[0, 0, 0], X=data[['X', ]], t=data['T'], delta=data['D'], cut_points=[3.5, 5])

    def test_pwe_binary(self, data):
        # R code for comparison
        # ---
        # library(survival)
        # d = data.frame(X=c(1, 1, 0, 1, 0, 1, 1))
        # d$T = c(1, 2, 3, 4, 5, 6, 7)
        # d$D = c(1, 0, 1, 1, 0, 1, 0)
        # d_split <- survSplit(Surv(T, D) ~ X,
        #                      data = d, cut = c(3.5),
        #                      episode = "interval")
        # d_split$exposure <- d_split$T - d_split$tstart
        # fit_pwe <- glm(D ~ factor(interval) + X + offset(log(exposure)), data = d_split,
        #                family = poisson(link = "log"))
        # summary(fit_pwe)
        comparison_theta = np.asarray([0.03389431, -2.32558926, 0.91166888])

        def psi(theta):
            return ee_piecewise_exp(theta=theta, X=data[['X', ]],
                                    t=data['T'], delta=data['D'], cut_points=[3.5, 7])

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # Checking point estimates
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

        # Checking covariance estimates
        # Not checking sandwich, since R treats observations as independent so won't match

    def test_pwe_continuous(self, data):
        # R code for comparison
        # ---
        # library(survival)
        # d = data.frame(X=c(1, 2, -1, 1, 0, 3, 2))
        # d$T = c(1, 2, 3, 4, 5, 6, 7)
        # d$D = c(1, 0, 1, 1, 0, 1, 0)
        # d_split <- survSplit(Surv(T, D) ~ X,
        #                      data = d, cut = c(3.5),
        #                      episode = "interval")
        # d_split$exposure <- d_split$T - d_split$tstart
        # fit_pwe <- glm(D ~ factor(interval) + X + offset(log(exposure)), data = d_split,
        #                family = poisson(link = "log"))
        # summary(fit_pwe)
        comparison_theta = np.asarray([-0.3453364, -2.0097005, 1.1997716])

        def psi(theta):
            return ee_piecewise_exp(theta=theta, X=data[['Z', ]],
                                    t=data['T'], delta=data['D'], cut_points=[3.5, 7])

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # Checking point estimates
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

        # Checking covariance estimates
        # Not checking sandwich, since R treats observations as independent so won't match

    def test_pwe_weighted(self, data):
        # R code for comparison
        # ---
        # library(survival)
        # d = data.frame(X=c(1, 2, -1, 1, 0, 3, 2))
        # d$T = c(1, 2, 3, 4, 5, 6, 7)
        # d$D = c(1, 0, 1, 1, 0, 1, 0)
        # d_split <- survSplit(Surv(T, D) ~ X,
        #                      data = d, cut = c(3.5),
        #                      episode = "interval")
        # d_split$exposure <- d_split$T - d_split$tstart
        # fit_pwe <- glm(D ~ factor(interval) + X + offset(log(exposure)), data = d_split,
        #                family = poisson(link = "log"))
        # summary(fit_pwe)
        comparison_theta = np.asarray([-0.6097656, -2.0476928, 1.3862944])

        def psi(theta):
            return ee_piecewise_exp(theta=theta, X=data[['X', ]],
                                    t=data['T'], delta=data['D'], cut_points=[3.5, 7], weights=data['W'])

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # Checking point estimates
        npt.assert_allclose(estr.theta, comparison_theta, atol=1e-6)

        # Checking covariance estimates
        # Not checking sandwich, since R treats observations as independent so won't match


class TestEstimatingEquationsDiscreteSurvival:
    # Discrete-time survival analysis estimating equation tests

    @pytest.fixture
    def data(self):
        d = pd.DataFrame()
        d['W'] = [1, 1, 1, 0, 0, 0, 0, 0]
        d['X'] = [1, 0, 1, 0, 1, 1, 0, 0]
        d['Z'] = [-1, 0, 1, 2, 3, -2, -3, 0]
        d['T'] = [1, 2, 5, 1, 1, 2, 2, 3]
        d['D'] = [1, 1, 0, 0, 1, 1, 1, 1]
        d['w'] = [1, 2, 5, 1.2, 2, 1, 3, 0.5]
        d['I'] = 1
        return d

    @pytest.fixture
    def data_long(self):
        d = pd.DataFrame()
        d['W'] = [1,
                  1, 1,
                  1, 1, 1, 1, 1,
                  0,
                  0,
                  0, 0,
                  0, 0,
                  0, 0, 0]
        d['X'] = [1,
                  0, 0,
                  1, 1, 1, 1, 1,
                  0,
                  1,
                  1, 1,
                  0, 0,
                  0, 0, 0]
        d['Z'] = [-1,
                  0, 0,
                  1, 1, 1, 1, 1,
                  2,
                  3,
                  -2, -2,
                  -3, -3,
                  0, 0, 0]
        d['T'] = [1,
                  1, 2,
                  1, 2, 3, 4, 5,
                  1,
                  1,
                  1, 2,
                  1, 2,
                  1, 2, 3]
        d['D'] = [1,
                  0, 1,
                  0, 0, 0, 0, 0,
                  0,
                  1,
                  0, 1,
                  0, 1,
                  0, 0, 1]
        d['w'] = [1,
                  2, 2,
                  5, 5, 5, 5, 5,
                  1.2,
                  2,
                  1, 1,
                  3, 3,
                  0.5, 0.5, 0.5]
        d['wtv'] = [1,
                    2, 1,
                    3, 2, 1, 2, 3,
                    1.2,
                    2,
                    1, 2,
                    1, 5,
                    0.5, 6, 2.1]
        d['I'] = 1
        return d

    def test_plogit_error_sdim(self, data):
        d = data
        t_steps = np.asarray(range(1, np.max(d['T'])-1))
        intercept = np.ones(t_steps.shape)[:, None]
        s_matrix = np.concatenate([intercept, t_steps[:, None]], axis=1)

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'],
                             S=s_matrix)

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0., 0.])
        with pytest.raises(ValueError, match="unit-time intervals were created"):
            estr.estimate()

    def test_plogit_error_wdim(self, data):
        d = data
        weight_short = [[1, 0],
                        [2, 1],
                        [3, 2],
                        [1, 2],
                        [1, 5],
                        [0.5, 6],
                        [1, 2],
                        [1, 5]]

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'],
                             weights=weight_short)

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0., 0.])
        with pytest.raises(ValueError, match="2D weight matrix is provided"):
            estr.estimate()

    def test_plogit_disjoint(self, data, data_long):
        d, dl = data, data_long

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'], S=None)

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0., 0.])
        estr.estimate()

        # Fitting a pooled logistic regression model to a long data set (as default standard)
        glm = smf.glm("D ~ X + Z + C(T)", dl, family=sm.families.Binomial()).fit()
        ordering = [-2, -1, 0, 1, 2]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params)[ordering],
                            atol=1e-6)

        # NOTE: standard errors won't match exactly due to how everything is constructed (but both are valid estimators)

    def test_plogit_linear(self, data, data_long):
        d, dl = data, data_long

        # Constructing time design matrix
        t_steps = np.asarray(range(1, np.max(d['T']) + 1))
        intercept = np.ones(t_steps.shape)[:, None]
        s_matrix = np.concatenate([intercept, t_steps[:, None]], axis=1)

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'], S=s_matrix)

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0.])
        estr.estimate()

        # Fitting a pooled logistic regression model to a long data set (as default standard)
        glm = smf.glm("D ~ X + Z + T", dl, family=sm.families.Binomial()).fit()
        ordering = [1, 2, 0, -1]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params)[ordering],
                            atol=1e-6)

        # NOTE: standard errors won't match exactly due to how everything is constructed (but both are valid estimators)

    def test_plogit_quadratic(self, data, data_long):
        d, dl = data, data_long

        # Constructing time design matrix
        t_steps = np.asarray(range(1, np.max(d['T']) + 1))
        intercept = np.ones(t_steps.shape)[:, None]
        s_matrix = np.concatenate([intercept, t_steps[:, None], t_steps[:, None]**2], axis=1)

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'], S=s_matrix)

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0., 0.])
        estr.estimate()

        # Fitting a pooled logistic regression model to a long data set (as default standard)
        dl['Tsq'] = dl['T']**2
        glm = smf.glm("D ~ X + Z + T + Tsq", dl, family=sm.families.Binomial()).fit()
        ordering = [1, 2, 0, -2, -1]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params)[ordering],
                            atol=1e-6)

        # NOTE: standard errors won't match exactly due to how everything is constructed (but both are valid estimators)

    def test_plogit_fixedweights(self, data, data_long):
        d, dl = data, data_long

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'], S=None, weights=d['w'])

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0., 0.])
        estr.estimate()

        # Fitting a pooled logistic regression model to a long data set (as default standard)
        glm = smf.glm("D ~ X + Z + C(T)", dl, family=sm.families.Binomial(), freq_weights=dl['w']).fit()
        ordering = [-2, -1, 0, 1, 2]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params)[ordering],
                            atol=1e-6)

        # NOTE: standard errors won't match exactly due to how everything is constructed (but both are valid estimators)

    def test_plogit_varyweights(self, data, data_long):
        d, dl = data, data_long
        weight_tvary = [[1, 0, 0],
                        [2, 1, 0],
                        [3, 2, 1],
                        [1.2, 1, 1],
                        [2, 0, 0],
                        [1, 2, 9],
                        [1, 5, 0],
                        [0.5, 6, 2.1]]

        def psi(theta):
            return ee_plogit(theta, X=d[['X', 'Z']], t=d['T'], delta=d['D'], S=None, weights=weight_tvary)

        estr = MEstimator(psi, init=[0., 0., ] + [-2., 0., 0.])
        estr.estimate()

        # Fitting a pooled logistic regression model to a long data set (as default standard)
        glm = smf.glm("D ~ X + Z + C(T)", dl, family=sm.families.Binomial(), freq_weights=dl['wtv']).fit()
        ordering = [-2, -1, 0, 1, 2]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params)[ordering],
                            atol=1e-6)

        # NOTE: standard errors won't match exactly due to how everything is constructed (but both are valid estimators)

    def test_plogit_subset_times(self, data, data_long):
        d, dl = data, data_long

        def psi(theta):
            return ee_plogit(theta, X=d[['Z', ]], t=d['T'], delta=d['D'],
                             S=None, unique_times=[1, 2])

        estr = MEstimator(psi, init=[0., ] + [-2., 0.])
        estr.estimate()

        # Fitting a pooled logistic regression model to a long data set (as default standard)
        glm = smf.glm("D ~ Z + C(T)", dl.loc[dl['T'] <= 2], family=sm.families.Binomial()).fit()
        ordering = [-1, 0, 1]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params)[ordering],
                            atol=1e-6)

        # NOTE: standard errors won't match exactly due to how everything is constructed (but both are valid estimators)


class TestEstimatingEquationsSummaryMeasures:

    def test_rmst_error_not_zero(self):
        times = [0.5, 1, 3, 5, 7, 10]
        points = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        with pytest.raises(ValueError, match="function `ee_rmst` expects"):
            ee_rmst(theta=[0, ], times=times, survival=points, t=np.asarray([1, ]))

    def test_rmst_error_length(self):
        with pytest.raises(ValueError, match="`survival` must have"):
            times = [0, 1, 3, 5, 7]
            points = [0, 0.1, -0.1, 0.2, 0.3, -0.4]
            ee_rmst(theta=[0, ], times=times, survival=points, t=np.asarray([1, ]))

        with pytest.raises(ValueError, match="`survival` must have"):
            times = [0, 1, 3, 5, 7, 10]
            points = [0, 0.1, -0.1, 0.2, 0.3]
            ee_rmst(theta=[0, ], times=times, survival=points, t=np.asarray([1, ]))

    def test_rmst_lhs(self):
        times = [0, 1, 3, 5, 7, 10]
        points = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        # By-hand
        area = ((1 * 0) +     # (1-0) * 0
                (2 * 0.1) +   # (3-1) * 0.1
                (2 * -0.1) +  # (5-3) * -0.1
                (2 * 0.2) +   # (7-5) * 0.2
                (3 * 0.3))    # (10-7) * 0.3

        # Estimating function
        rmst = ee_rmst(theta=[0, ], times=times, survival=points, t=np.asarray([1, ]), method='left')

        # Checking these match
        npt.assert_allclose(rmst[0], area, atol=1e-8)

    def test_rmst_rhs(self):
        times = [0, 1, 3, 5, 7, 10]
        points = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        # By-hand
        area = ((1 * 0.1) +     # (1-0) * 0.1
                (2 * -0.1) +    # (3-1) * -0.1
                (2 * 0.2) +     # (5-3) * 0.2
                (2 * 0.3) +     # (7-5) * 0.3
                (3 * -0.4))     # (10-7) * -0.4

        # Estimating function
        rmst = ee_rmst(theta=[0, ], times=times, survival=points, t=np.asarray([1, ]), method='right')

        # Checking these match
        npt.assert_allclose(rmst[0], area, atol=1e-8)

    def test_rmst_trpz(self):
        times = [0, 1, 3, 5, 7, 10]
        points = [0, 0.1, -0.1, 0.2, 0.3, -0.4]

        # By-hand
        area = ((1 * 0.05) +     # (1-0) * (0.1 + 0)/2
                (2 * 0.) +       # (3-1) * (-0.1 + 0.1)/2
                (2 * 0.05) +     # (5-3) * (0.2 - 0.1)/2
                (2 * 0.25) +     # (7-5) * (0.3 + 0.2)/2
                (3 * -0.05))     # (10-7) * (0.3 - 0.4)/2

        # Estimating function
        rmst = ee_rmst(theta=[0, ], times=times, survival=points, t=np.asarray([1, ]), method='trapezoid')

        # Checking these match
        npt.assert_allclose(rmst[0], area, atol=1e-8)
