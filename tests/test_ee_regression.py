####################################################################################################################
# Tests for built-in estimating equations -- regression
####################################################################################################################

import pytest
import numpy as np
import numpy.testing as npt
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.othermod.betareg import BetaModel

from delicatessen import MEstimator
from delicatessen.estimating_equations import (ee_regression, ee_glm, ee_beta_regression, ee_mlogit, ee_tobit,
                                               ee_robust_regression, ee_expectile_regression, ee_cbps,
                                               ee_ridge_regression, ee_lasso_regression, ee_dlasso_regression,
                                               ee_elasticnet_regression,
                                               ee_additive_regression,
                                               ee_meta_regression, ee_meta_random)
from delicatessen.utilities import additive_design_matrix, inverse_logit


@pytest.fixture
def data_c():
    d = pd.DataFrame()
    d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
    d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    d['Y'] = [1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5]
    d['F'] = [1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3]
    d['w'] = [2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2]
    d['I'] = 1
    return d


@pytest.fixture
def data_b():
    d = pd.DataFrame()
    d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
    d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    d['Y'] = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0]
    d['F'] = [1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3]
    d['w'] = [2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2]
    d['I'] = 1
    return d


@pytest.fixture
def data_cp():
    d = pd.DataFrame()
    d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
    d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    d['Y'] = [1, 5, 1, 9, 1, 4, 3, 3, 1, 2, 4, 2, 3, 6, 6, 8, 7, 1, 2, 5]
    d['F'] = [1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3]
    d['w'] = [2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2]
    d['I'] = 1
    return d


class TestEstimatingEquationsRegression:

    @pytest.fixture
    def data_m(self):
        d = pd.DataFrame()
        d['W0'] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        d['Y0'] = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
        d['Y1'] = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
        d['Y2'] = [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1]
        d['offset'] = [.1, -.1, .2, -.2, -.2, .1, .1, .1, -.1, .1, .1, .1, .1, -.1]
        d['C'] = 1
        return d

    @pytest.fixture
    def data_mw(self):
        d = pd.DataFrame()
        d['W0'] = [0, 0, 0, 1, 1, 1]
        d['Y0'] = [1, 0, 0, 1, 0, 0]
        d['Y1'] = [0, 1, 0, 0, 1, 0]
        d['Y2'] = [0, 0, 1, 0, 0, 1]
        d['weight'] = [4, 2, 3, 1, 2, 2]
        d['C'] = 1
        return d

    @pytest.fixture
    def data_unit(self):
        d = pd.DataFrame()
        d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
        d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        d['Y'] = [0.9, 0.99, 0.87, 0.75, 0.64, 0.2, 0.1, 0.14, 0.25, 0.33, 0.84, 0.72, 0.53, 0.41, 0.21, 0.05, 0.03,
                  0.88, 0.43, 0.333]
        d['F'] = [1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3]
        d['w'] = [2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2]
        d['I'] = 1
        return d

    def test_error_regression(self):
        """Test for error raised when incorrect regression name is provided
        """
        n = 100
        data = pd.DataFrame()
        data['x1'] = np.random.normal(size=n)
        data['x2'] = data['x1'] + np.random.normal(scale=0.1, size=n)
        data['c'] = 1
        data['y'] = 5 + data['x1'] + np.random.normal(size=n)
        Xvals = np.asarray(data[['c', 'x1', 'x2']])
        yvals = np.asarray(data['y'])

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model=748)

        estr = MEstimator(psi, init=[5, 1, 1])
        with pytest.raises(ValueError, match="The model argument"):
            estr.estimate(solver='lm')

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model='magic')

        estr = MEstimator(psi, init=[5, 1, 1])
        with pytest.raises(ValueError, match="Invalid input"):
            estr.estimate(solver='lm')

    def test_ols(self, data_c):
        """Tests linear regression with the built-in estimating equation.
        """
        d = data_c

        def psi_builtin_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='linear')

        estr = MEstimator(psi_builtin_regression, init=[0., 0., 0.])
        estr.estimate()

        # Statsmodels function equivalent
        glm = smf.glm("Y ~ X + Z", d).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(estr.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_ols_offset(self, data_c):
        """Tests linear regression with the built-in estimating equation and an offset term.
        """
        d = data_c

        def psi_builtin_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 offset=d['F'], model='linear')

        mpee = MEstimator(psi_builtin_regression, init=[0.1, 0.1, 0.1])
        mpee.estimate()

        # Statsmodels function equivalent
        glm = smf.glm("Y ~ X + Z", d, offset=d['F']).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mpee.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mpee.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mpee.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_wls(self, data_c):
        """Tests weighted linear regression
        """
        d = data_c

        def psi_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='linear', weights=d['w'])

        mestimator = MEstimator(psi_regression, init=[0.1, 0.1, 0.1])
        mestimator.estimate()

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, freq_weights=d['w']).fit(cov_type="cluster",
                                                               cov_kwds={"groups": d.index, "use_correction": False})

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestimator.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mestimator.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_wls_offset(self, data_c):
        """Tests weighted linear regression with an offset term
        """
        d = data_c

        def psi_regression(theta):
            return ee_regression(theta,
                                 X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='linear', weights=d['w'], offset=d['F'])

        mestimator = MEstimator(psi_regression, init=[0.1, 0.1, 0.1])
        mestimator.estimate()

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, freq_weights=d['w'],
                      offset=d['F']).fit(cov_type="cluster",
                                         cov_kwds={"groups": d.index, "use_correction": False})

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestimator.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mestimator.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_logistic(self, data_b):
        d = data_b

        def psi_builtin_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='logistic')

        mpee = MEstimator(psi_builtin_regression, init=[0., 0., 0.])
        mpee.estimate()

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, family=sm.families.Binomial()).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mpee.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mpee.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mpee.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_logistic_offset(self, data_b):
        d = data_b

        def psi_builtin_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='logistic', offset=d['F'])

        mpee = MEstimator(psi_builtin_regression, init=[0., 0., 0.])
        mpee.estimate()

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, family=sm.families.Binomial(), offset=d['F']).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mpee.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mpee.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-5)

        # Checking confidence interval estimates
        npt.assert_allclose(mpee.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-5)

    def test_weighted_logistic(self, data_b):
        d = data_b

        def psi_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='logistic', weights=d['w'])

        mestimator = MEstimator(psi_regression, init=[0., 2., -1.])
        mestimator.estimate(solver='lm')

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, freq_weights=d['w'],
                      family=sm.families.Binomial()).fit(cov_type="cluster",
                                                         cov_kwds={"groups": d.index,
                                                                   "use_correction": False})

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestimator.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-5)

        # Checking confidence interval estimates
        npt.assert_allclose(mestimator.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-5)

    def test_poisson(self, data_cp):
        d = data_cp

        def psi_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='poisson')

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm')

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, family=sm.families.Poisson()).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestimator.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mestimator.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_poisson_offset(self, data_cp):
        d = data_cp

        def psi_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='poisson', offset=d['F'])

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm')

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, offset=d['F'], family=sm.families.Poisson()).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestimator.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mestimator.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_weighted_poisson(self, data_cp):
        d = data_cp

        def psi_regression(theta):
            return ee_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                 model='poisson', weights=d['w'])

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm')

        # Comparing to statsmodels GLM (with robust covariance)
        glm = smf.glm("Y ~ X + Z", d, freq_weights=d['w'],
                      family=sm.families.Poisson()).fit(cov_type="cluster",
                                                        cov_kwds={"groups": d.index,
                                                                  "use_correction": False})

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestimator.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(mestimator.confidence_intervals(),
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_mlogit(self, data_m):
        # Setup data
        d = data_m
        y = np.asarray(d[['Y0', 'Y1', 'Y2']])
        X = np.asarray(d[['C', 'W0']])

        # M-estimator
        def psi(theta):
            return ee_mlogit(theta=theta, X=X, y=y)

        estr = MEstimator(psi, init=[0., 0., 0., 0.])
        estr.estimate(solver='lm')

        # Statsmodels as the reference
        model = sm.MNLogit(y, X)
        fm = model.fit(cov_type="HC1")
        ref_params = list(fm.params[:, 0]) + list(fm.params[:, 1])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            ref_params,
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance,
                            np.asarray(fm.cov_params()),
                            atol=1e-5)

    def test_mlogit_weights(self, data_m, data_mw):
        # Setup data
        d = data_m
        y = np.asarray(d[['Y0', 'Y1', 'Y2']])
        X = np.asarray(d[['C', 'W0']])

        # M-estimator for reference
        def psi(theta):
            return ee_mlogit(theta=theta, X=X, y=y)

        estr1 = MEstimator(psi, init=[0., 0., 0., 0.])
        estr1.estimate(solver='lm')
        ref_par = np.asarray(estr1.theta)

        # Setup data
        d = data_mw
        y = np.asarray(d[['Y0', 'Y1', 'Y2']])
        X = np.asarray(d[['C', 'W0']])
        w = np.asarray(d['weight'])

        # M-estimator for reference
        def psi(theta):
            return ee_mlogit(theta=theta, X=X, y=y, weights=w)

        estr2 = MEstimator(psi, init=[0., 0., 0., 0.])
        estr2.estimate(solver='lm')
        wgt_par = np.asarray(estr2.theta)

        # Checking mean estimate
        npt.assert_allclose(wgt_par,
                            ref_par,
                            atol=1e-6)

    def test_mlogit_offset(self, data_m):
        # Setup data
        d = data_m
        y = np.asarray(d[['Y0', 'Y1', 'Y2']])
        X = np.asarray(d[['C', 'W0']])

        # M-estimator
        def psi(theta):
            return ee_mlogit(theta=theta, X=X, y=y,
                             offset=d['offset'])

        estr = MEstimator(psi, init=[0., 0., 0., 0.])
        estr.estimate(solver='lm', tolerance=1e-12)

        # SAS as the reference
        # NOTE: I cannot find a variance reference. SAS doesn't offer it for proc logistic and genmod does not support
        #       unranked multinomial logistic. R's mlogit doesn't allow the specification of the offset. So, I can only
        #       compare coefficients here.
        # SAS code used for the comparison:
        # data dat;
        #     input w y offset weight;
        #     datalines;
        # 0 1   0.1 1
        # 0 1  -0.1 1
        # 0 1   0.2 2
        # 0 1  -0.2 1
        # 0 2  -0.2 3
        # 0 2   0.1 4
        # 0 3   0.1 2
        # 0 3   0.1 1
        # 0 3  -0.1 1
        # 1 1   0.1 1
        # 1 2   0.1 1
        # 1 2   0.1 1
        # 1 3   0.1 1
        # 1 3  -0.1 5
        # ;
        # run;
        # proc logistic data = dat;
        # 	class y (ref = "1") / param = ref;
        # 	model y = w / link = glogit offset = offset gconv=1e-12;
        # 	ods output ParameterEstimates=or;
        # run;
        # proc print data=or label;
        #     format _numeric_ 12.10;
        #     var _numeric_;
        #     title "Odds Ratio Estimates";
        # run;
        ref_params = [-0.6920875177, 1.3271570373, -0.2866227784, 0.9216939568]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            ref_params,
                            atol=5e-5)

    def test_beta_regression(self, data_unit):
        # Setup data
        d = data_unit
        y = d['Y']
        X = d[['I', 'X', 'Z']]

        # M-estimator
        def psi(theta):
            return ee_beta_regression(theta=theta, X=X, y=y)

        estr = MEstimator(psi, init=[0., 0., 0., 1.])
        estr.estimate(solver='lm')

        # Beta regression model from statsmodels
        brm = BetaModel.from_formula("Y ~ X + Z", d).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(brm.params),
                            atol=1e-5)

        # Checking variance estimates
        npt.assert_allclose(estr.variance,
                            np.asarray(brm.cov_params()),
                            atol=1e-5)

        # Checking confidence interval estimates
        npt.assert_allclose(estr.confidence_intervals(),
                            np.asarray(brm.conf_int()),
                            atol=1e-5)

    def test_beta_regression_weighted(self, data_unit):
        # Setup data
        d = data_unit
        y = d['Y']
        X = d[['I', 'X', 'Z']]

        # M-estimator
        def psi(theta):
            return ee_beta_regression(theta=theta, X=X, y=y, weights=d['w'])

        estr = MEstimator(psi, init=[0., 0., 0., 1.])
        estr.estimate(solver='lm')

        # Beta regression model from R -- statsmodels doesn't support weights as of 0.14.6
        params_r = [-0.09136912, 0.12214362, 0.01469653, np.log(2.12562)]
        # library(betareg)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(0.9, 0.99, 0.87, 0.75, 0.64, 0.2, 0.1, 0.14, 0.25, 0.33, 0.84, 0.72,
        #         0.53, 0.41, 0.21, 0.05, 0.03, 0.88, 0.43, 0.333)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # brm = betareg(Y ~ X + Z, data=d, weights=d$w)
        # brm$coefficients

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(params_r),
                            atol=1e-5)

    def test_beta_regression_offset(self, data_unit):
        # Setup data
        d = data_unit
        y = d['Y']
        X = d[['I', 'X', 'Z']]

        # M-estimator
        def psi(theta):
            return ee_beta_regression(theta=theta, X=X, y=y, offset=d['F'])

        estr = MEstimator(psi, init=[0., 0., 0., 1.])
        estr.estimate(solver='lm')

        # Beta regression model from R -- statsmodels doesn't support weights as of 0.14.6
        params_r = [-1.79966257, -0.03431921, 0.61100350, np.log(1.421446)]
        # library(betareg)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(0.9, 0.99, 0.87, 0.75, 0.64, 0.2, 0.1, 0.14, 0.25, 0.33, 0.84, 0.72,
        #         0.53, 0.41, 0.21, 0.05, 0.03, 0.88, 0.43, 0.333)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # brm = betareg(Y ~ X + Z, data=d, weights=d$w)
        # brm$coefficients

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(params_r),
                            atol=1e-5)

    def test_tobit_nocensor(self, data_c):
        """Tests tobit regression with the built-in estimating equation where there is no censoring
        (should match ordinary least squares).
        """
        d = data_c

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'])

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        estr.estimate()

        # Statsmodels function equivalent
        glm = smf.glm("Y ~ X + Z", d).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(estr.theta[:-1],
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance[:-1, :-1],
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Checking confidence interval estimates
        npt.assert_allclose(estr.confidence_intervals()[:-1, :],
                            np.asarray(glm.conf_int()),
                            atol=1e-6)

    def test_tobit_bound_error(self, data_c):
        d = data_c
        d['Y'] = np.clip(d['Y'], a_min=-1, a_max=None)

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], lower=1, upper=-1)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        with pytest.raises(ValueError, match="lower limit must be less"):
            estr.estimate()

    def test_tobit_outside_error(self, data_c):
        d = data_c
        d['Y'] = np.clip(d['Y'], a_min=-1, a_max=7)

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], lower=0)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        with pytest.raises(ValueError, match="outcome values below"):
            estr.estimate()

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], upper=6)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        with pytest.raises(ValueError, match="outcome values above"):
            estr.estimate()

    def test_tobit_leftcensor(self, data_c):
        """Tests tobit regression with the built-in estimating equation where there is left censoring.
        """
        d = data_c
        d['Y'] = np.clip(d['Y'], a_min=-1, a_max=None)

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], lower=-1)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        estr.estimate(deriv_method='exact')

        # External references (computed using R)
        params_r = [3.1249449, -0.8430839, -0.7554957, 1.2358093]
        covar_r = [[1.7340345, 0.356371175, -1.6957726, -0.116061154],
                   [0.3563712, 0.334559929, -0.2012443, -0.005948351],
                   [-1.6957726, -0.201244275, 2.5729051, 0.163625885],
                   [-0.1160612, -0.005948351, 0.1636259, 0.039433557]]
        # library(censReg)
        # library(sandwich)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$Y1 = ifelse(d$Y < -1, -1, d$Y)
        # fm = censReg(Y1 ~ X + Z, data=d, left=-1, right=Inf)
        # fm$estimate
        # sandwich(fm)

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            params_r,
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance,
                            covar_r,
                            atol=1e-6)

    def test_tobit_rightcensor(self, data_c):
        """Tests tobit regression with the built-in estimating equation where there is right censoring.
        """
        d = data_c
        d['Y'] = np.clip(d['Y'], a_min=None, a_max=6)

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], upper=6)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        estr.estimate(deriv_method='exact')

        # External references (computed using R)
        params_r = [3.8586445, -0.7017182, -1.3210794, 1.1919088]
        covar_r = [[2.02425845, 0.21659087, -1.980594441, 0.063522753],
                   [0.21659087, 0.24168749, -0.205385127, 0.030067468],
                   [-1.98059444, -0.20538513, 2.520687648, 0.002658435],
                   [0.06352275, 0.03006747, 0.002658435, 0.037757640]]
        # library(censReg)
        # library(sandwich)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$Y2 = ifelse(d$Y > 6, 6, d$Y)
        # fm = censReg(Y2 ~ X + Z, data=d, left=-Inf, right=6)
        # fm$estimate
        # sandwich(fm)

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            params_r,
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance,
                            covar_r,
                            atol=1e-6)

    def test_tobit_bothcensor(self, data_c):
        """Tests tobit regression with the built-in estimating equation where there is left and right censoring.
        """
        d = data_c
        d['Y'] = np.clip(d['Y'], a_min=-1, a_max=6)

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], lower=-1, upper=6)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        estr.estimate(deriv_method='exact')

        # External references (computed using R)
        params_r = [3.7780813, -0.9871113, -1.5731947, 1.3763457]
        covar_r = [[2.797477016, 0.35112326, -2.74532477, 0.005894499],
                   [0.351123261, 0.48426941, -0.19709335, -0.022729087],
                   [-2.745324773, -0.19709335, 3.60100542, 0.022945235],
                   [0.005894499, -0.02272909, 0.02294524, 0.076574230]]
        # library(censReg)
        # library(sandwich)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$Y3 = ifelse(d$Y > 6, 6, ifelse(d$Y < -1, -1, d$Y))
        # fm = censReg(Y3 ~ X + Z, data=d, left=-1, right=6)
        # fm$estimate
        # sandwich(fm)

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            params_r,
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance,
                            covar_r,
                            atol=1e-6)

    def test_tobit_offset(self, data_c):
        """Tests tobit regression with the built-in estimating equation where there is left and right censoring.
        """
        d = data_c

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], offset=d['F'])

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        estr.estimate(deriv_method='exact')

        # Comparing to statsmodels GLM (with robust covariance)
        # NOTE: not actually assessing censoring, since R doesn't support and no option in Python. This just checks
        #   that offset is integrated as expected (not the ideal test here)
        glm = smf.glm("Y ~ X + Z", d, offset=d['F'], family=sm.families.Gaussian()).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(estr.theta[:-1],
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(estr.variance[:-1, :-1],
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_tobit_weight(self, data_c):
        """Tests tobit regression with the built-in estimating equation where there is left and right censoring.
        """
        d = data_c
        d['Y'] = np.clip(d['Y'], a_min=-1, a_max=6)

        def psi_builtin_regression(theta):
            return ee_tobit(theta, X=d[['I', 'X', 'Z']], y=d['Y'], weights=d['w'], lower=-1, upper=6)

        estr = MEstimator(psi_builtin_regression, init=[np.mean(d['Y']), 0., 0., 0.])
        estr.estimate()

        # External references (computed using R)
        # NOTE: censReg doesn't support weights, so I just expanded out the data by weight counts and compared point
        params_r = [0.1517922, -1.7236757, 2.2968616, 1.4548301]
        # dl = transform(d[rep(1:nrow(d), d$w), ])
        # fm = censReg(Y3 ~ X + Z, data=dl, left=-1, right=6)
        # fm$estimate

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            params_r,
                            atol=1e-6)

    def test_expectile_error(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=-0.1)

        estr = MEstimator(psi, init=[5, 1, 1])
        with pytest.raises(ValueError, match="Expectile regression is only defined for values"):
            estr.estimate()

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=1.0001)

        estr = MEstimator(psi, init=[5, 1, 1])
        with pytest.raises(ValueError, match="Expectile regression is only defined for values"):
            estr.estimate()

    def test_expectile_ols(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model='linear')

        estr_ref = MEstimator(psi, init=[5, 1, 1])
        estr_ref.estimate()

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=0.5)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate()

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            estr_ref.theta,
                            atol=1e-6)

        # Checking covariance estimate
        npt.assert_allclose(estr.variance,
                            estr_ref.variance,
                            atol=1e-6)

    def test_expectile_ols_offset(self, data_c):
        """Tests linear regression with the built-in estimating equation and an offset term.
        """
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model='linear', offset=d['F'])

        estr_ref = MEstimator(psi, init=[5, 1, 1])
        estr_ref.estimate()

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=0.5, offset=d['F'])

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate()

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            estr_ref.theta,
                            atol=1e-6)

        # Checking covariance estimate
        npt.assert_allclose(estr.variance,
                            estr_ref.variance,
                            atol=1e-6)

    def test_expectile_wls(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model='linear', weights=d['w'])

        estr_ref = MEstimator(psi, init=[5, 1, 1])
        estr_ref.estimate()

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=0.5, weights=d['w'])

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate()

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            estr_ref.theta,
                            atol=1e-6)

        # Checking covariance estimate
        npt.assert_allclose(estr.variance,
                            estr_ref.variance,
                            atol=1e-6)

    def test_expectile75_intercept(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', ]])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=0.75)

        estr = MEstimator(psi, init=[5, ])
        estr.estimate()

        # External references (computed using R)
        # library(expectreg)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # ex = expectreg.ls(Y ~ 1, data=d, lambda=0, expectiles=c(0.75))
        # ex$intercepts
        params_r = [4.470588, ]

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            params_r,
                            atol=1e-6)

    def test_expectile75(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=0.75)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate()

        # External references (computed using R)
        # library(expectreg)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # ex = expectreg.ls(Y ~ Z + X, data=d, lambda=0, expectiles=c(0.75))
        # ex$intercepts
        # ex$coefficients
        params_r = [4.370062, -0.3950426, -0.943842]

        # Checking mean estimate
        npt.assert_allclose(estr.theta[1:],
                            params_r[1:],
                            atol=1e-6)

        # Checking intercept (expectreg does centering, which I don't do)
        X_raw = np.asarray(d[['X', 'Z']])
        beta = estr.theta[1:]
        adjustment = np.mean(X_raw, axis=0) @ beta
        intercept = estr.theta[0] + adjustment
        npt.assert_allclose(intercept,
                            params_r[0],
                            atol=1e-6)

    def test_expectile15(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='linear', tau=0.15)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate()

        # External references (computed using R)
        # library(expectreg)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 5)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # ex = expectreg.ls(Y ~ Z + X, data=d, lambda=0, expectiles=c(0.15))
        # ex$intercepts
        # ex$coefficients
        params_r = [1.099318, -0.9068782, 0.7807924]

        # Checking mean estimate
        npt.assert_allclose(estr.theta[1:],
                            params_r[1:],
                            atol=1e-6)

        # Checking intercept (expectreg does centering, which I don't do)
        X_raw = np.asarray(d[['X', 'Z']])
        beta = estr.theta[1:]
        adjustment = np.mean(X_raw, axis=0) @ beta
        intercept = estr.theta[0] + adjustment
        npt.assert_allclose(intercept,
                            params_r[0],
                            atol=1e-6)

    def test_expectile_logit(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model='logistic')

        estr_ref = MEstimator(psi, init=[0, 0, 0])
        estr_ref.estimate()

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='logistic', tau=0.5)

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            estr_ref.theta,
                            atol=1e-6)

        # Checking covariance estimate
        npt.assert_allclose(estr.variance,
                            estr_ref.variance,
                            atol=1e-6)

    def test_expectile_poisson(self, data_cp):
        d = data_cp
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_regression(theta, X=Xvals, y=yvals, model='poisson')

        estr_ref = MEstimator(psi, init=[0, 0, 0])
        estr_ref.estimate()

        def psi(theta):
            return ee_expectile_regression(theta, X=Xvals, y=yvals, model='poisson', tau=0.5)

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            estr_ref.theta,
                            atol=1e-6)

        # Checking covariance estimate
        npt.assert_allclose(estr.variance,
                            estr_ref.variance,
                            atol=1e-6)

    def test_cbps_overall(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_cbps(theta, X=Xvals, y=yvals)

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # External references (computed using R)
        # library(WeightIt)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$I = 1
        # out <- weightit(Y ~ X + Z, data=d, method='cbps', estimand='ATE')
        # out$ps
        preds = [0.5189507, 0.4474343, 0.4831060, 0.5189507, 0.5546014, 0.5189507, 0.4122956, 0.4474343, 0.4831060,
                 0.5896990, 0.3154535, 0.4499230, 0.4499230, 0.3803970, 0.3803970, 0.3472148, 0.4856188, 0.4147355,
                 0.3803970, 0.4147355]

        # Checking model predicted values
        npt.assert_allclose(inverse_logit(np.dot(Xvals, estr.theta)),
                            preds,
                            atol=1e-6)

    def test_cbps_weights(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        weight = np.asarray(d['w'])

        def psi(theta):
            return ee_cbps(theta, X=Xvals, y=yvals, weights=weight)

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # External references (computed using R)
        # library(WeightIt)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$I = 1
        # out <- weightit(Y ~ X + Z, data=d, method='cbps', estimand='ATE', s.weights=d$w)
        # out$ps
        preds = [0.4579011, 0.3040818, 0.3779249, 0.4579011, 0.5401073, 0.4579011, 0.2391208, 0.3040818, 0.3779249,
                 0.6201877, 0.2851721, 0.5985271, 0.5985271, 0.4354108, 0.4354108, 0.3567774, 0.6745642, 0.5174333,
                 0.4354108, 0.5174333]

        # Checking model predicted values
        npt.assert_allclose(inverse_logit(np.dot(Xvals, estr.theta)),
                            preds,
                            atol=1e-6)

    def test_cbps_y1(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_cbps(theta, X=Xvals, y=yvals, balance_to=1)

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # External references (computed using R)
        # library(WeightIt)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$I = 1
        # out <- weightit(Y ~ X + Z, data=d, method='cbps', estimand='ATT')
        # out$ps
        preds = [0.5200888, 0.4526595, 0.4863118, 0.5200888, 0.5536830, 0.5200888, 0.4194344, 0.4526595, 0.4863118,
                 0.5867940, 0.3189384, 0.4457158, 0.4457158, 0.3802881, 0.3802881, 0.3489881, 0.4793040, 0.4126161,
                 0.3802881, 0.4126161]

        # Checking model predicted values
        npt.assert_allclose(inverse_logit(np.dot(Xvals, estr.theta)),
                            preds,
                            atol=1e-6)

    def test_cbps_y0(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_cbps(theta, X=Xvals, y=yvals, balance_to=0)

        estr = MEstimator(psi, init=[0, 0, 0])
        estr.estimate()

        # External references (computed using R)
        # library(WeightIt)
        # d = data.frame(X = c(1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0))
        # d$Z = c(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        # d$Y = c(1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0)
        # d$F = c(1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3)
        # d$w = c(2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2)
        # d$I = 1
        # out <- weightit(Y ~ X + Z, data=d, method='cbps', estimand='ATC')
        # out$ps
        preds = [0.5181453, 0.4427121, 0.4803165, 0.5181453, 0.5557672, 0.5181453, 0.4057531, 0.4427121, 0.4803165,
                 0.5927604, 0.3124412, 0.4543326, 0.4543326, 0.3808468, 0.3808468, 0.3458473, 0.4920526, 0.4171296,
                 0.3808468, 0.4171296]

        # Checking model predicted values
        npt.assert_allclose(inverse_logit(np.dot(Xvals, estr.theta)),
                            preds,
                            atol=1e-6)


class TestEstimatingEquationsRegressionRobust:

    @pytest.fixture
    def data_r(self):
        d = pd.DataFrame()
        d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
        d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        d['Y'] = [1, 5, 1, 9, -1, 4, 3, 3, 1, -2, 4, -2, 3, 6, 6, 8, 7, 1, -2, 15]
        d['F'] = [1, 1, 1, 2, 2, 2, 3, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 3, 3]
        d['w'] = [2, 1, 5, 1, 2, 7, 3, 1, 2, 2, 3, 9, 1, 1, 1, 5, 1, 1, 6, 2]
        d['I'] = 1
        return d

    def test_error_robust(self, data_r):
        d = data_r
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_robust_regression(theta, X=Xvals, y=yvals, model='logistic', k=5)

        estr = MEstimator(psi, init=[5, 1, 1])
        with pytest.raises(ValueError, match="only supports linear"):
            estr.estimate(solver='lm')

    def test_robust_eq_to_linear(self, data_r):
        d = data_r
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi_linear(theta):
            return ee_regression(theta, X=Xvals, y=yvals,
                                 model='linear')

        linear = MEstimator(psi_linear, init=[0., 0., 0.])
        linear.estimate(solver='lm')

        def psi_robust(theta):
            return ee_robust_regression(theta, X=Xvals, y=yvals,
                                        model='linear', k=200)

        robust = MEstimator(psi_robust, init=[0., 0., 0.])
        robust.estimate(solver='lm')

        # Checking mean estimate
        npt.assert_allclose(linear.theta,
                            robust.theta,
                            atol=1e-6)

    def test_robust_linear_offset(self, data_r):
        d = data_r
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        offset = np.asarray(d['F'])

        def psi_linear(theta):
            return ee_regression(theta, X=Xvals, y=yvals,
                                 model='linear', offset=offset)

        linear = MEstimator(psi_linear, init=[0., 0., 0.])
        linear.estimate(solver='lm')

        def psi_robust(theta):
            return ee_robust_regression(theta, X=Xvals, y=yvals,
                                        model='linear', k=200, offset=offset)

        robust = MEstimator(psi_robust, init=[0., 0., 0.])
        robust.estimate(solver='lm')

        # Checking mean estimate
        npt.assert_allclose(linear.theta,
                            robust.theta,
                            atol=1e-6)


class TestEstimatingEquationsRegressionPenalty:

    def test_error_penalized(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear',
                                       penalty=[0.5, 5.], weights=None)

        estr = MEstimator(psi, init=[5, 1, 1])
        with pytest.raises(ValueError, match="The penalty term must"):
            estr.estimate(solver='lm')

    def test_ridge_ols(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        # Penalty of 0.5
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear', penalty=0.5, weights=None)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')

        ridge = sm.OLS(yvals, Xvals).fit_regularized(L1_wt=0., alpha=0.5 / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(ridge.params),
                            atol=1e-6)

        # Penalty of 5.0
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear', penalty=5.0, weights=None)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')
        ridge = sm.OLS(yvals, Xvals).fit_regularized(L1_wt=0., alpha=5. / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(ridge.params),
                            atol=1e-6)

        # Testing array of penalty terms
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear', penalty=[0., 5., 2.], weights=None)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')

        ridge = sm.OLS(yvals, Xvals).fit_regularized(L1_wt=0., alpha=np.array([0., 5., 2.]) / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(ridge.params),
                            atol=1e-6)

    def test_ridge_ols_offset(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        # Penalty of 0.5
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear',
                                       penalty=[0., 5., 2.], weights=None, offset=d['F'])

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')
        ridge = sm.OLS(yvals - d['F'], Xvals,).fit_regularized(L1_wt=0.,
                                                               alpha=np.array([0., 5., 2.]) / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(ridge.params),
                            atol=1e-6)

    def test_ridge_wls(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        weights = np.asarray(d['w'])

        # Penalty of 0.5
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear', penalty=0.5, weights=weights)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')
        wridge = sm.WLS(yvals, Xvals, weights=weights).fit_regularized(L1_wt=0., alpha=0.5 / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(wridge.params),
                            atol=1e-6)

        # Penalty of 5.0
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear', penalty=5.0, weights=weights)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')
        wridge = sm.WLS(yvals, Xvals, weights=weights).fit_regularized(L1_wt=0., alpha=5. / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(wridge.params),
                            atol=1e-6)

        # Testing array of penalty terms
        def psi(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals, model='linear', penalty=[0., 5., 2.], weights=weights)

        estr = MEstimator(psi, init=[5, 1, 1])
        estr.estimate(solver='lm')
        wridge = sm.WLS(yvals, Xvals, weights=weights).fit_regularized(L1_wt=0.,
                                                                       alpha=np.array([0., 5., 2.]) / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(wridge.params),
                            atol=1e-6)

    def test_additive_ols(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        spec = [None, {"knots": [-1, 0, 1], "penalty": 15}, None]

        # Testing array of penalty terms
        def psi(theta):
            return ee_additive_regression(theta, X=Xvals, y=yvals, model='linear', specifications=spec)

        estr = MEstimator(psi, init=[5, 1, 0, 0, 0])
        estr.estimate(solver='lm')

        design, penalty = additive_design_matrix(X=Xvals, specifications=spec, return_penalty=True)
        ridge = sm.OLS(yvals, design).fit_regularized(L1_wt=0., alpha=np.array(penalty)/Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(ridge.params),
                            atol=1e-6)

    def test_additive_wls(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        weights = np.asarray(d['w'])
        spec = [None, {"knots": [-1, 0, 1], "penalty": 15}, None]

        # Testing array of penalty terms
        def psi(theta):
            return ee_additive_regression(theta, X=Xvals, y=yvals, model='linear',
                                          specifications=spec, weights=weights)

        estr = MEstimator(psi, init=[5, 1, 0, 0, 0])
        estr.estimate(solver='lm')

        design, penalty = additive_design_matrix(X=Xvals, specifications=spec, return_penalty=True)
        ridge = sm.WLS(yvals, design, weights=weights).fit_regularized(L1_wt=0.,
                                                                       alpha=np.array(penalty)/Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(ridge.params),
                            atol=1e-6)

    def test_dlasso_ols(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        weights = np.asarray(d['w'])

        # Testing array of penalty terms
        def psi(theta):
            return ee_dlasso_regression(theta, X=Xvals, y=yvals, model='linear',
                                        penalty=[0, 10, 10], weights=None)

        estr = MEstimator(psi, init=[3, -1, 0])
        estr.estimate(solver='lm')

        lasso = sm.WLS(yvals, Xvals).fit_regularized(L1_wt=1., alpha=np.array([0, 10, 10])/Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(lasso.params),
                            atol=1e-6)

    def test_dlasso_wls(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        weights = np.asarray(d['w'])

        # Testing array of penalty terms
        def psi(theta):
            return ee_dlasso_regression(theta, X=Xvals, y=yvals, model='linear',
                                        penalty=[0, 10, 10], weights=weights)

        estr = MEstimator(psi, init=[3, -1, 0])
        estr.estimate(solver='lm')

        lasso = sm.WLS(yvals, Xvals, weights=weights).fit_regularized(L1_wt=1.,
                                                                      alpha=np.array([0, 10, 10])/Xvals.shape[0])
        # Checking mean estimate
        npt.assert_allclose(estr.theta,
                            np.asarray(lasso.params),
                            atol=1e-6)

    def test_lasso_ols(self, data_c):
        """Tests linear regression with the built-in estimating equation.
        """
        d = data_c

        def psi_builtin_regression(theta):
            return ee_lasso_regression(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                                       model='linear', penalty=1.)

        estr = MEstimator(psi_builtin_regression, init=[0., 0., 0.])
        estr.estimate()

    def test_ridge_logistic(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi_regression(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='logistic', penalty=0.5, weights=None)

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm', tolerance=1e-12)

        f = sm.families.Binomial()
        lgt = sm.GLM(yvals, Xvals, family=f).fit_regularized(L1_wt=0., alpha=0.5 / Xvals.shape[0], tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=1e-5)

        def psi_regression(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='logistic', penalty=15., weights=None)

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='hybr', tolerance=1e-12)

        f = sm.families.Binomial()
        lgt = sm.GLM(yvals, Xvals, family=f).fit_regularized(L1_wt=0., alpha=15. / Xvals.shape[0], tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=5e-4)

        def psi_regression(theta):
            return ee_ridge_regression(theta,
                                       X=Xvals, y=yvals,
                                       model='logistic', penalty=[0., 5., 2.], weights=None)

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='hybr', tolerance=1e-12)

        f = sm.families.Binomial()
        lgt = sm.GLM(yvals, Xvals, family=f).fit_regularized(L1_wt=0., alpha=np.array([0., 5., 2.]) / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=5e-4)

    def test_additive_logistic(self, data_b):
        d = data_b
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        spec = [None, {"knots": [-1, 0, 1], "penalty": 15}, None]

        def psi_regression(theta):
            return ee_additive_regression(theta, X=Xvals, y=yvals,
                                          model='logistic',
                                          specifications=spec)

        mestimator = MEstimator(psi_regression, init=[0., 2., 0., 0., 0.])
        mestimator.estimate(solver='lm', tolerance=1e-12)

        design, penalty = additive_design_matrix(X=Xvals, specifications=spec, return_penalty=True)
        f = sm.families.Binomial()
        lgt = sm.GLM(yvals, design, family=f).fit_regularized(L1_wt=0., alpha=np.array(penalty)/Xvals.shape[0],
                                                              tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=1e-3)

    def test_ridge_poisson(self, data_cp):
        d = data_cp
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi_regression(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='poisson', penalty=0.5, weights=None)

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm', tolerance=1e-12)

        f = sm.families.Poisson()
        lgt = sm.GLM(yvals, Xvals, family=f).fit_regularized(L1_wt=0., alpha=0.5 / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=1e-5)

        def psi_regression(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='poisson', penalty=2.5, weights=None)

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm', tolerance=1e-12)

        lgt = sm.GLM(yvals, Xvals, family=f).fit_regularized(L1_wt=0., alpha=2.5 / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=1e-5)

        def psi_regression(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='poisson', penalty=[0., 5., 2.5], weights=None)

        mestimator = MEstimator(psi_regression, init=[0., 0., 0.])
        mestimator.estimate(solver='lm', tolerance=1e-12)

        lgt = sm.GLM(yvals, Xvals, family=f).fit_regularized(L1_wt=0., alpha=np.asarray([0., 5., 2.5]) / Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=1e-5)

    def test_additive_poisson(self, data_cp):
        d = data_cp
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])
        spec = [None, {"knots": [-1, 0, 1], "penalty": 3}, None]

        def psi_regression(theta):
            return ee_additive_regression(theta, X=Xvals, y=yvals,
                                          model='poisson',
                                          specifications=spec)

        mestimator = MEstimator(psi_regression, init=[0., 2., 0., 0., 0.])
        mestimator.estimate(solver='lm')

        design, penalty = additive_design_matrix(X=Xvals, specifications=spec, return_penalty=True)
        f = sm.families.Poisson()
        lgt = sm.GLM(yvals, design, family=f).fit_regularized(L1_wt=0., alpha=np.array(penalty)/Xvals.shape[0])

        # Checking mean estimate
        npt.assert_allclose(mestimator.theta,
                            np.asarray(lgt.params),
                            atol=1e-5)

    def test_elasticnet(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi_ridge(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='linear',
                                       penalty=[0., 5., 2.])

        ridge = MEstimator(psi_ridge, init=[0., 0., 0.])
        ridge.estimate(solver='lm')

        def psi_elastic(theta):
            return ee_elasticnet_regression(theta, X=Xvals, y=yvals,
                                            model='linear',
                                            penalty=[0., 5., 2.], ratio=0)

        elastic = MEstimator(psi_elastic, init=[0., 0., 0.])
        elastic.estimate(solver='lm')

        # Checking mean estimate
        npt.assert_allclose(ridge.theta,
                            elastic.theta,
                            atol=1e-5)

    def test_elasticnet_offset(self, data_c):
        d = data_c
        Xvals = np.asarray(d[['I', 'X', 'Z']])
        yvals = np.asarray(d['Y'])

        def psi_ridge(theta):
            return ee_ridge_regression(theta, X=Xvals, y=yvals,
                                       model='linear', penalty=[0., 5., 2.], offset=d['F'])

        ridge = MEstimator(psi_ridge, init=[0., 0., 0.])
        ridge.estimate(solver='lm')

        def psi_elastic(theta):
            return ee_elasticnet_regression(theta, X=Xvals, y=yvals,
                                            model='linear', penalty=[0., 5., 2.], ratio=0, offset=d['F'])

        elastic = MEstimator(psi_elastic, init=[0., 0., 0.])
        elastic.estimate(solver='lm')

        # Checking mean estimate
        npt.assert_allclose(ridge.theta,
                            elastic.theta,
                            atol=1e-5)


class TestEstimatingEquationsGLM:

    @pytest.fixture
    def data_cpp(self):
        d = pd.DataFrame()
        d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
        d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        d['Y'] = [0, 0, 0, 0, 0, 15, 15, 25, 25, 45, 0, 0, 0, 0, 15, 15, 15, 25, 25, 35]
        d['w'] = [1, 1, 1, 1, 2, 1, 1, 1, 3, 2, 1, 1, 1, 1, 1, 1, 2, 3, 1, 1]
        d['I'] = 1
        return d

    @pytest.fixture
    def data_g(self):
        # Example data comes from R's MASS library
        d = pd.DataFrame()
        d['X'] = np.log([5, 10, 15, 20, 30, 40, 60, 80, 100])
        d['Y'] = [118, 58, 42, 35, 27, 25, 21, 19, 18]
        d['w'] = [1, 2, 1, 3, 1, 6, 1, 2, 3]
        d['I'] = 1
        return d

    def test_glm_normal_identity(self, data_c):
        d = data_c

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='normal', link='identity')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm')

        fam = sm.families.Gaussian(sm.families.links.Identity())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_normal_log(self, data_c):
        d = data_c

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='normal', link='log')

        mestr = MEstimator(psi, init=[2., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Gaussian(sm.families.links.Log())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_poisson_identity(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='poisson', link='identity')

        mestr = MEstimator(psi, init=[1., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Poisson(sm.families.links.Identity())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_poisson_log(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='poisson', link='log')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Poisson(sm.families.links.Log())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_poisson_sqrt(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='poisson', link='sqrt')

        mestr = MEstimator(psi, init=[2., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Poisson(sm.families.links.Sqrt())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_binomial_logit(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='logit')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.Logit())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_binomial_log(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='log')

        mestr = MEstimator(psi, init=[-.9, 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.Log())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_binomial_identity(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='identity')

        mestr = MEstimator(psi, init=[.2, 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.Identity())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_binomial_probit(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='probit')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.Probit())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_binomial_cauchy(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='cauchy')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.Cauchy())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_binomial_cloglog(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='cloglog')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.CLogLog())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_binomial_loglog(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='loglog')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.LogLog())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_binomial_logit_offset(self, data_b):
        d = data_b

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='binomial', link='logit',
                          offset=d['F'])

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Binomial(sm.families.links.Logit())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], offset=d['F'], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_gamma_log(self, data_g):
        d = data_g

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X']], y=d['Y'],
                          distribution='gamma', link='log')

        mestr = MEstimator(psi, init=[0., 0., 1.])
        mestr.estimate(solver='lm', maxiter=5000)

        # Log-Gamma with statsmodels (only includes scale parameters)
        fam = sm.families.Gamma(sm.families.links.Log())
        glm = sm.GLM(d['Y'], d[['I', 'X']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta[0:2],
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance[0:2, 0:2],
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

        # Previously solved log Gamma shape parameter using MASS
        # library(MASS)
        # clotting <- data.frame(
        #     u = c(5,10,15,20,30,40,60,80,100),
        #     lot1 = c(118,58,42,35,27,25,21,19,18),
        #     lot2 = c(69,35,26,21,18,16,13,12,12))
        # clot1 <- glm(lot1 ~ log(u), data = clotting, family = Gamma(link='log'))
        # summary(clot1)
        # gamma.shape(clot1)
        alpha_param = np.log(55.51389)

        # Checking SNM parameters
        npt.assert_allclose(mestr.theta[2],
                            alpha_param,
                            atol=1e-4)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_gamma_identity(self, data_g):
        d = data_g

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X']], y=d['Y'],
                          distribution='gamma', link='identity')

        mestr = MEstimator(psi, init=[100., -10., 10.])
        mestr.estimate(solver='lm', maxiter=5000)

        # Log-Gamma with statsmodels (only includes scale parameters)
        fam = sm.families.Gamma(sm.families.links.Identity())
        glm = sm.GLM(d['Y'], d[['I', 'X']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta[0:2],
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance[0:2, 0:2],
                            np.asarray(glm.cov_params()),
                            rtol=1e-4)

        # Previously solved log Gamma shape parameter using MASS
        # library(MASS)
        # clotting <- data.frame(
        #     u = c(5,10,15,20,30,40,60,80,100),
        #     lot1 = c(118,58,42,35,27,25,21,19,18),
        #     lot2 = c(69,35,26,21,18,16,13,12,12))
        # clot1 <- glm(lot1 ~ log(u), data = clotting, family = Gamma(link='identity'))
        # summary(clot1)
        # gamma.shape(clot1)
        alpha_param = np.log(14.956340)

        # Checking SNM parameters
        npt.assert_allclose(mestr.theta[2],
                            alpha_param,
                            atol=1e-4)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_gamma_inverse(self, data_g):
        d = data_g

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X']], y=d['Y'],
                          distribution='gamma', link='inverse')

        mestr = MEstimator(psi, init=[0.1, 0.1, 2.])
        mestr.estimate(solver='lm', maxiter=5000)

        # Log-Gamma with statsmodels (only includes scale parameters)
        fam = sm.families.Gamma(sm.families.links.InversePower())
        glm = sm.GLM(d['Y'], d[['I', 'X']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta[0:2],
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance[0:2, 0:2],
                            np.asarray(glm.cov_params()),
                            rtol=1e-5)

        # Previously solved log Gamma shape parameter using MASS
        # library(MASS)
        # clotting <- data.frame(
        #     u = c(5,10,15,20,30,40,60,80,100),
        #     lot1 = c(118,58,42,35,27,25,21,19,18),
        #     lot2 = c(69,35,26,21,18,16,13,12,12))
        # clot1 <- glm(lot1 ~ log(u), data = clotting, family = Gamma(link='inverse'))
        # summary(clot1)
        # gamma.shape(clot1)
        alpha_param = np.log(538.1315)

        # Checking SNM parameters
        npt.assert_allclose(mestr.theta[2],
                            alpha_param,
                            atol=1e-4)

    def test_glm_gamma_log_weighted(self, data_g):
        d = data_g

        # Using the weights
        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X']], y=d['Y'],
                          distribution='gamma', link='log',
                          weights=d['w'])

        westr = MEstimator(psi, init=[0., 0., 0.])
        westr.estimate(solver='lm', maxiter=5000)

        # Using an expanded data frame instead
        ld = pd.DataFrame(np.repeat(d.values,
                                    d['w'],
                                    axis=0),
                          columns=d.columns)

        def psi(theta):
            return ee_glm(theta, X=ld[['I', 'X']], y=ld['Y'],
                          distribution='gamma', link='log')

        uestr = MEstimator(psi, init=[0., 0., 0.])
        uestr.estimate(solver='lm', maxiter=5000)

        # Checking mean estimate
        npt.assert_allclose(westr.theta,
                            uestr.theta,
                            atol=1e-6)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_invnormal_identity(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='inverse_normal', link='identity')

        mestr = MEstimator(psi, init=[2., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.InverseGaussian(sm.families.links.Identity())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_invnormal_log(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='inverse_normal', link='log')

        mestr = MEstimator(psi, init=[0., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.InverseGaussian(sm.families.links.Log())
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_tweedie_log(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=1.5)

        mestr = MEstimator(psi, init=[2., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Tweedie(sm.families.links.Log(), var_power=1.5)
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_tweedie_error(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=-1)

        mestr = MEstimator(psi, init=[2., 0., 0.])
        with pytest.raises(ValueError, match="non-negative"):
            mestr.estimate(solver='lm', maxiter=5000)

    def test_glm_tweedie_lessthan1(self, data_cpp):
        d = data_cpp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=0.5)

        mestr = MEstimator(psi, init=[2., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Tweedie(sm.families.links.Log(), var_power=0.5)
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_tweedie_identity(self, data_cp):
        d = data_cp

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=1.5)

        mestr = MEstimator(psi, init=[2., 0., 0.])
        mestr.estimate(solver='lm', maxiter=5000)

        fam = sm.families.Tweedie(sm.families.links.Log(), var_power=1.5)
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1")

        # Checking mean estimate
        npt.assert_allclose(mestr.theta,
                            np.asarray(glm.params),
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(mestr.variance,
                            np.asarray(glm.cov_params()),
                            atol=1e-6)

    def test_glm_tweedie_poisson(self, data_cp):
        d = data_cp

        # Using the weights
        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=1)

        testr = MEstimator(psi, init=[0., 0., 0.])
        testr.estimate(solver='lm', maxiter=5000)

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='poisson', link='log')

        sestr = MEstimator(psi, init=[0., 0., 0.])
        sestr.estimate(solver='lm', maxiter=5000)

        # Checking mean estimate
        npt.assert_allclose(testr.theta,
                            sestr.theta,
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(testr.variance,
                            sestr.variance,
                            rtol=1e-6)

    def test_glm_tweedie_gamma(self, data_cp):
        d = data_cp

        # Using the weights
        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=2)

        testr = MEstimator(psi, init=[0., 0., 0.])
        testr.estimate(solver='lm', maxiter=5000)

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='gamma', link='log')

        sestr = MEstimator(psi, init=[0., 0., 0., 0.])
        sestr.estimate(solver='lm', maxiter=5000)

        # Checking mean estimate
        npt.assert_allclose(testr.theta,
                            sestr.theta[0:3],
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(testr.variance,
                            sestr.variance[0:3, 0:3],
                            atol=1e-6)

    def test_glm_tweedie_invnormal(self, data_cp):
        d = data_cp

        # Using the weights
        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='tweedie', link='log',
                          hyperparameter=3)

        testr = MEstimator(psi, init=[0., 0., 0.])
        testr.estimate(solver='lm', maxiter=5000)

        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='inverse_normal', link='log')

        sestr = MEstimator(psi, init=[0., 0., 0.])
        sestr.estimate(solver='lm', maxiter=5000)

        # Checking mean estimate
        npt.assert_allclose(testr.theta,
                            sestr.theta,
                            atol=1e-6)

        # Checking variance estimates
        npt.assert_allclose(testr.variance,
                            sestr.variance,
                            rtol=1e-6)

    def test_glm_nb_log(self, data_cpp):
        d = data_cpp

        # M-estimation negative binomial
        def psi(theta):
            ef_glm = ee_glm(theta[:-1], X=d[['I', 'X', 'Z']], y=d['Y'],
                            distribution='nb', link='log')
            # Transform with exponentiation to compare back to statsmodels
            ef_ta = np.ones(d.shape[0])*(np.exp(theta[-2]) - theta[-1])
            return np.vstack([ef_glm, ef_ta])

        mestr = MEstimator(psi, init=[0., 0., 0., -2., 1.])
        mestr.estimate(solver='lm', maxiter=5000)

        # Negative Binomial using statsmodels
        nb = sm.NegativeBinomial(d['Y'], d[['I', 'X', 'Z']],
                                 loglike_method='nb2').fit(cov_type="HC1",
                                                           tol=1e-10,
                                                           method='newton')

        # Checking mean estimate
        npt.assert_allclose(list(mestr.theta[:3]) + [mestr.theta[-1], ],
                            np.asarray(nb.params),
                            atol=1e-6)

        # Checking variance estimates
        cov_mat = np.asarray(nb.cov_params())
        npt.assert_allclose(mestr.variance[:3, :3],
                            np.asarray(cov_mat[:3, :3]),
                            atol=1e-6)

        # Checking covariance for nuisance parameters (since there is an extra transform)
        npt.assert_allclose(mestr.variance[-1, -1],
                            np.asarray(cov_mat[-1, -1]),
                            atol=1e-4)
        npt.assert_allclose(mestr.variance[0, -1],
                            np.asarray(cov_mat[0, -1]),
                            atol=1e-4)
        npt.assert_allclose(mestr.variance[1, -1],
                            np.asarray(cov_mat[1, -1]),
                            atol=1e-4)
        npt.assert_allclose(mestr.variance[2, -1],
                            np.asarray(cov_mat[2, -1]),
                            atol=1e-4)

    @pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
    def test_glm_nb_identity(self, data_cpp):
        d = data_cpp

        # M-estimation negative binomial
        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='nb', link='identity')

        mestr = MEstimator(psi, init=[20., 0., 0., 1.])
        mestr.estimate(solver='lm', maxiter=5000)

        # Negative Binomial using statsmodels
        fam = sm.families.NegativeBinomial(sm.families.links.Identity(), alpha=np.exp(mestr.theta[-1]))
        glm = sm.GLM(d['Y'], d[['I', 'X', 'Z']], family=fam).fit(cov_type="HC1", tol=1e-12)

        # Checking mean estimate
        npt.assert_allclose(mestr.theta[:3],
                            np.asarray(glm.params),
                            atol=1e-5)

        # Checking variance estimates
        # Can't check variances since statsmodels NB ignores the uncertainty in alpha

    def test_glm_nb_weighted(self, data_cpp):
        d = data_cpp

        # M-estimation negative binomial
        def psi(theta):
            return ee_glm(theta, X=d[['I', 'X', 'Z']], y=d['Y'],
                          distribution='nb', link='log', weights=d['w'])

        estr = MEstimator(psi, init=[0., 0., -2., 1.])
        estr.estimate(solver='lm', maxiter=5000)

        glm = sm.NegativeBinomial(np.repeat(d['Y'], d['w']), np.repeat(d[['I', 'X', 'Z']], d['w'], axis=0),
                                  loglike_method='nb2').fit(disp=0, method='newton', tolerance=1e-11)

        # Checking mean estimate
        npt.assert_allclose(estr.theta[:3],
                            np.asarray(glm.params)[:3],
                            atol=1e-5)
        npt.assert_allclose(np.exp(estr.theta[-1]),
                            np.asarray(glm.params)[-1],
                            atol=1e-5)

        # Checking variance estimates
        # Can't check variances since statsmodels NB ignores the uncertainty in alpha


class TestRandomEffectRegression:

    @pytest.fixture
    def data_meta(self):
        # Example data comes from R's MASS library
        d = pd.DataFrame()
        d['X'] = [0, 0, 1, 1, 0, 0, 1, 2, 1, 0, 0, 1, 0]
        d['P'] = [-0.889, -1.585, -1.348, -1.442, -0.218, -0.786, -1.621, 0.0120, -0.469, -1.371, -0.339, 0.446, -0.017]
        d['V'] = [0.326, 0.195, 0.415, 0.020, 0.051, 0.007, 0.223, 0.004, 0.056, 0.073, 0.012, 0.533, 0.071]
        d['I'] = 1
        return d

    def test_meta_random(self, data_meta):
        d = data_meta

        def psi(theta):
            return ee_meta_regression(theta, point_est=d['P'], var_est=d['V'])

        estr = MEstimator(psi, init=[np.mean(d['P']), 0.])
        estr.estimate(solver='lm')

        # Internal comparison
        def psi(theta):
            return ee_meta_random(theta, point_est=d['P'], var_est=d['V'])

        estr_ref = MEstimator(psi, init=[np.mean(d['P']), 0.])
        estr_ref.estimate(solver='lm', deriv_method='exact')

        # Checking mean estimate
        npt.assert_allclose(estr.theta, estr_ref.theta, atol=1e-6)

        # Checking variance estimates
        # npt.assert_allclose(estr.variance, estr_ref.variance, atol=1e-6)
        # NOTE: these variances are not necessarily exactly equal

    def test_meta_regression(self, data_meta):
        d = data_meta

        def psi(theta):
            return ee_meta_regression(theta, point_est=d['P'], var_est=d['V'], X=d[['I', 'X']])

        estr = MEstimator(psi, init=[np.mean(d['P']), 0., 0.1])
        estr.estimate(solver='lm')

        # External references (computed using R)
        comparison_theta = [-0.7878061, 0.1331194, np.log(0.3481587)]
        # library(metafor)
        # d = data.frame(X = c(0, 0, 1, 1, 0, 0, 1, 2, 1, 0, 0, 1, 0))
        # d$P = c(-0.889, -1.585, -1.348, -1.442, -0.218, -0.786, -1.621, 0.0120, -0.469, -1.371, -0.339, 0.446, -0.017)
        # d$V = c(0.326, 0.195, 0.415, 0.020, 0.051, 0.007, 0.223, 0.004, 0.056, 0.073, 0.012, 0.533, 0.071)
        # res <- rma(d$P, d$V, mods = ~ X, data = d, method='EB')
        # res$beta
        # res$tau2

        # Checking mean estimate
        npt.assert_allclose(estr.theta, comparison_theta, atol=5e-6)

        # Checking variance estimates
        # NOTE: covariances may differ due to differences between variance estimators across software
