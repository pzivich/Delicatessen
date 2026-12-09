#####################################################################################################################
# Estimating functions for dose-response analyses
#####################################################################################################################

import numpy as np

from delicatessen.utilities import robust_loss_functions
from delicatessen.estimating_equations.processing import prep_vector


def ee_emax(theta, dose, response, robust=None, k=None):
    r"""Estimating equations for the (hyperbolic) E-max model, or Hill Equation.

    The E-max model describes the dose-response relationship as concave monotone defined by three parameters: the
    zero-dose response, the maximum response (E-max) and the dose producing half maximal effect (ED50). The assumed
    model is

    .. math::

        R = \theta_{z} + \frac{(\theta_{m} - \theta{z}) D}{\theta_{50} + D}

    where :math:`R` is the response and :math:`D` is the dose. Here, :math:`\theta_{z}` is the zero-dose response,
    :math:`\theta_{m}` is the maximum response and :math:`\theta_{50}` is the dose with 50% of maximal response. The
    corresponding estimating equations for this model are

    .. math::

        \sum_{i=1}^n
        \begin{bmatrix}
            R_i - \theta_{z} - \frac{\theta_{m} D_i}{\theta_{50} + D_i} \\
            \left( R_i - \theta_{z} - \frac{\theta_{m} D_i}{\theta_{50} + D_i} \right) \times
            \left( \frac{D_i}{\theta_{50} + D_i} \right) \\
            \left( R_i - \theta_{z} - \frac{\theta_{m} D_i}{\theta_{50} + D_i} \right) \times
            \left( \frac{-\theta_{m} D_i}{\theta_{50} + D_i} \right) \\
        \end{bmatrix}
        = 0

    The first estimating equation is for the zero-dose response, the second estimating equations is for the maximum
    response and the third estimating equation is for 50% maximal response.

    Note
    ----
    This implementation supports both the E-max model (dose increases response) and the I-max model (dose decreases
    response). Depending on the relationship observed in the data, set the starting values for the zero dose and
    maximum response starting values (i.e., E-max has ``zero < max`` and I-max has ``zero > max``).

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta consists of 3 values.
    dose : ndarray, list, vector
        1-dimensional vector of `n` dose values.
    response : ndarray, list, vector
        1-dimensional vector of `n` response values.
    robust : None, str, optional
        Robust loss function to control the influence of outliers. Default is ``None``, which uses the standard
        (non-outlier) robust version of the model. For a complete set of options for the outlier-robust functions, see
        the ``robust_loss_functions`` documentation.
    k : None, int, float, optional
        Tuning or hyperparameter for the chosen outlier-robust function. Notice that the choice of hyperparameter
        should depend on the chosen loss function.

    Returns
    -------
    array :
        Returns a 3-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equations with ``ee_emax`` should be done similar to the following

    >>> from delicatessen import MEstimator
    >>> from delicatessen.data import load_inderjit
    >>> from delicatessen.estimating_equations import ee_emax

    For demonstration, we use dose-response data from Inderjit et al. (2002), which can be loaded from ``delicatessen``
    directly. Notice that here the response data is modified to correspond to the descrease in root length (since
    the E-max model assumes increase dose leads to increased response). This example is purely for illustration and
    one may not think this is the appopriately model for this context

    >>> d = load_inderjit()                   # Loading array of data
    >>> response = np.max(d[:, 0]) - d[:, 0]  # Response data
    >>> dose = d[:, 1]                        # Dose data

    Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_emax(theta=theta, dose=dose, response=response)

    This model can be difficult to solve. To make the solving process more stable, we provide starting values for the
    root-finding process based on the observed data

    >>> estr = MEstimator(psi, init=[np.min(response), np.max(response), np.median(dose)])
    >>> estr.estimate(solver='lm')

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Inspecting the parameter estimates

    >>> estr.theta[0]    # Zero-dose response
    >>> estr.theta[1]    # Maximum response
    >>> estr.theta[2]    # Dose that results in 50% of max response

    References
    ----------
    Bonate PL. *Pharmacokinetic-Pharmacodynamic Modeling and Simulation* 2nd edition. pg 101.

    Felmlee MA, Morris ME, & Mager DE. (2012). Mechanism-based pharmacodynamic modeling. *Methods Mol Biol*,
    929, 583–600.

    Fomenko I, Durst M, & Balaban D. (2006). Robust regression for high throughput drug screening.
    *Computer Methods and Programs in Biomedicine*, 82(1), 31-37.

    Lim C, Sen PK, & Peddada SD. (2013). Robust nonlinear regression in applications.
    *Journal of the Indian Society of Agricultural Statistics*. Indian Society of Agricultural Statistics, 67(2), 215.

    Wagner JG. (1968). Kinetics of pharmacologic response I. Proposed relationships between response and drug
    concentration in the intact animal and man. *Journal of Theoretical Biology*, 20(2), 173-201.
    """
    # Processing inputs
    r = prep_vector(response, name='response')                   # Convert to NumPy array
    d = prep_vector(dose, name='dose', n_obs=r.shape[0])         # Convert to NumPy array
    e_0 = theta[0]                                               # Minimum effect parameter
    e_max = theta[1]                                             # Max effect parameter
    e_50 = theta[2]                                              # 50% max effect parameter

    # Computing predicted value and residuals
    rhat = e_0 + (e_max * d) / (e_50 + d)                        # Predicted response
    residual = r - rhat                                          # Response-contribution

    # Outlier-robust function
    if robust is not None:                                       # Option for robust E-max model
        residual = robust_loss_functions(residual=residual,      # ... corresponding residual
                                         loss=robust, k=k)       # ... and specifications

    # Computing estimating equations
    ee_0 = residual                                              # E_min estimating equation
    ee_max = residual * (d / (e_50 + d))                         # E_max estimating equation
    ee_ec50 = residual * ((-e_max * d) / ((e_50 + d)**2))        # E_50 estimating equation

    # Returning stacked estimating equations
    return np.vstack([ee_0, ee_max, ee_ec50])


def ee_emax_ed(theta, dose, delta, ed50):
    r"""Estimating equation for the :math:`\delta`-effective dose with the E-max model. The estimating equation is

    .. math::

        \sum_{i=1}^n \left\{ \theta_z + \frac{(\theta_m - \theta_l) \theta_d}{\theta{50} + \theta_d} -
        \theta_m(1 - \delta) - \theta_z \delta \right\} = 0

    where :math:`\theta_d` is the :math:`ED(\delta)`, and the other :math:`\theta` are from a E-max model. For
    proper uncertainty estimation, this estimating equation should be stacked with the E-max model.

    Parameters
    ----------
    theta : int, float
        Theta value corresponding to the ED(delta).
    dose : ndarray, list, vector
        1-dimensional vector of `n` response values, used to construct correct shape for output.
    delta : float
        The effective dose level of interest, ED(delta).
    ed50 : float
        Estimated parameter for the ED50 from the PL.

    Returns
    -------
    array :
        Returns a 1-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equations for ED25 with ``ee_loglogistic`` should be done similar to the following

    >>> from delicatessen import MEstimator
    >>> from delicatessen.data import load_inderjit
    >>> from delicatessen.estimating_equations import ee_emax, ee_emax_ed

    For demonstration, we use dose-response data from Inderjit et al. (2002), which can be loaded from ``delicatessen``
    directly. Notice that here the response data is modified to correspond to the descrease in root length (since
    the E-max model assumes increase dose leads to increased response). This example is purely for illustration and
    one may not think this is the appopriately model for this context

    >>> d = load_inderjit()                   # Loading array of data
    >>> response = np.max(d[:, 0]) - d[:, 0]  # Response data
    >>> dose = d[:, 1]                        # Dose data

    Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     e_model = ee_emax(theta=theta, X=dose, y=response)
    >>>     ed_25 = ee_emax_ed(theta[3], dose=dose, delta=0.25,
    >>>                        ed50=theta[2])
    >>>     return np.vstack((e_model,
    >>>                       ed_25,))

    Notice that the estimating equations are stacked in the order of the parameters in ``theta`` (the first 3 belong to
    3PL and the last belong to ED(25)).

    >>> estr = MEstimator(psi, init=[np.max(response),
    >>>                              (np.max(response)+np.min(response)) / 2,
    >>>                              (np.max(response)+np.min(response)) / 2,
    >>>                              (np.max(response)+np.min(response)) / 2])
    >>> estr.estimate(solver='lm')

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Inspecting the parameter estimates

    >>> estr.theta[0]    # upper limit
    >>> estr.theta[1]    # ED(50)
    >>> estr.theta[2]    # steepness
    >>> estr.theta[3]    # ED(25)

    References
    ----------
    Bonate PL. *Pharmacokinetic-Pharmacodynamic Modeling and Simulation* 2nd edition. pg 153.
    """
    d = prep_vector(dose, name='dose')            # Converting to array to get shape
    n_obs = np.ones(d.shape[0])                   # Getting the number of observations
    ed_delta = delta / (1-delta) * ed50 - theta   # Transformation for estimating function
    return n_obs * ed_delta                       # Returning estimating equations


def ee_loglogistic(theta, dose, response, robust=None, k=None):
    r"""Estimating equations for the 4 parameter log-logistic dose-response model. The log-logistic model describes the
    dose-response relationship in terms of four parameters: the zero-dose response, the maximum response (E-max), the
    dose producing half maximal effect (ED50), and steepness of the dose-response curve. The assumed model is

    .. math::

        R_i = \theta_{z} + \frac{\theta_{m} - \theta_{z}}{1 + \exp\left[
        \theta_{s} (\log(D_i) - \log(\theta_{50})) \right]}

    where :math:`R` is the response and :math:`D` is the dose. Here, :math:`\theta_{z}` is the zero-dose response,
    :math:`\theta_{m}` is the maximum response, :math:`\theta_{50}` is the dose with 50% of maximal response, and
    :math:`\theta_{s}` is the slope. The corresponding estimating equations for this model are

    .. math::

        \sum_{i=1}^n
        \begin{bmatrix}
            -2 (Y_i - \hat{Y}_i) (1 - 1/(1 + \rho)) \\
            2 (Y_i - \hat{Y}_i) (1 / (1 + \rho))) \\
            2 (Y_i - \hat{Y}_i) (\theta_m - \theta_z) \frac{\theta_2}{\theta_1} \frac{\rho}{(1 + \rho)^2} \\
            2 (Y_i - \hat{Y}_i) (\theta_m - \theta_z) \log(D_i / \theta_1) \frac{\rho}{(1 + \rho)^2}
        \end{bmatrix}
        = 0

    where :math:`R_i` is the response of individual :math:`i`, :math:`D_i` is the dose,
    :math:`\rho = \frac{D_i}{\theta_{50}}^{\theta_s}`, and
    :math:`\hat{Y_i} = \theta_z + \frac{\theta_m - \theta_z}{1+\rho}`.

    Here, theta is a 1-by-4 array. The first theta corresponds to lower limit (:math:`\theta_z`), the second
    corresponds to the upper limit (:math:`\theta_m`), the third corresponds to the effective dose (ED50)
    (:math:`\theta_{50}`), and the fourth corresponds to the steepness (:math:`\theta_s`).

    Note
    ----
    This implementation supports models where dose increases response and dose decreases response. Depending on the
    relationship observed in the data, set the starting values for the lower and upper responses according (i.e.,
    increasing has ``lower < upper`` and descreasing has `` lower > upper``). The `steepness` parameter should be
    positive for increasing and negative for decreasing. If starting parameters are not chosen well, the model may not
    converge or converge to nonsensical values.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of 4 values. Outside of steepness (i.e., ``theta[2]``), non-negative starting values
        are recommended for the log-logistic model.
    dose : ndarray, list, vector
        1-dimensional vector of `n` dose values.
    response : ndarray, list, vector
        1-dimensional vector of `n` response values.
    robust : None, str, optional
        Robust loss function to control the influence of outliers. Default is ``None``, which uses the standard
        (non-outlier) robust version of the model. For a complete set of options for the outlier-robust functions, see
        the ``robust_loss_functions`` documentation.
    k : None, int, float, optional
        Tuning or hyperparameter for the chosen outlier-robust function. Notice that the choice of hyperparameter
        should depend on the chosen loss function.

    Returns
    -------
    array :
        Returns a 4-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_emax_sigmoid`` should be done similar to the following

    >>> from delicatessen import MEstimator
    >>> from delicatessen.data import load_inderjit
    >>> from delicatessen.estimating_equations import ee_loglogistic

    For demonstration, we use dose-response data from Inderjit et al. (2002), which can be loaded from ``delicatessen``
    directly.

    >>> d = load_inderjit()   # Loading array of data
    >>> resp_data = d[:, 0]   # Response data
    >>> dose_data = d[:, 1]   # Dose data

    Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_loglogistic(theta=theta, dose=dose_data, response=resp_data)

    The sigmoid E-max model is harder to solve compared to other estimating equations. Namely, the root-finder is not
    aware of implicit bounds on the parameters. To reduce non-convergence issues, we can give the root-finder good
    starting values.

    Here, we use some general starting values that should perform well in many cases. For the lower-bound, give the
    minimum response value as the initial. For ED50, give the mid-point between the maximum response and the minimum
    response. From the scatter plot of the dose-response, we see that the response increases as dose increases. So,
    the starting value for steepness should be positive. For the upper-bound, give the maximum response value as the
    initial.

    >>> estr = MEstimator(psi, init=[np.min(resp_data),
    >>>                              np.max(resp_data),
    >>>                              (np.max(resp_data)+np.min(resp_data)) / 2,
    >>>                              (np.max(resp_data)+np.min(resp_data)) / 2])
    >>> estr.estimate(solver='lm')

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Inspecting the parameter estimates

    >>> estr.theta[0]    # lower limit
    >>> estr.theta[1]    # upper limit
    >>> estr.theta[2]    # ED50
    >>> estr.theta[3]    # steepness

    One can also use ``ee_emax_sigmoid`` to estimate 3-parameter and 2-parameter log-logistic models. For these models,
    a constant is added to the input array and only a subset of the output estimating equations are used. The following
    is an example of how to estimate a 3 parameter log-logistic model, which assumes that the lower limit of the
    response is zero (this makes sense in the context of this application).

    >>> def psi(theta):
    >>>     theta = [0, ] + list(theta)    # Setting lower-limit manually to zero
    >>>     ee = ee_loglogistic(theta=theta, dose=dose_data, response=resp_data)
    >>>     return ee[1:, :]               # Return all estimating equations besides lower limit

    Since we are no longer root-finding for the lower limit (i.e., it is manually set to zero in ``psi``), only three
    starting values need to be provided

    >>> estr = MEstimator(psi, init=[(np.max(resp_data)+np.min(resp_data)) / 2,
    >>>                              (np.max(resp_data)+np.min(resp_data)) / 2,
    >>>                              np.max(resp_data)])
    >>> estr.estimate(solver='lm')

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Inspecting the parameter estimates (notice that the indices differ from the usual sigmoid E-max, since we dropped
    the lower-limit estimating equation).

    >>> estr.theta[0]    # upper limit
    >>> estr.theta[1]    # ED50
    >>> estr.theta[2]    # steepness

    References
    ----------
    An H, Justin TL, Aubrey GB, Marron JS, & Dittmer DP. (2019). dr4pl: A Stable Convergence Algorithm for the 4
    Parameter Logistic Model. *R J.*, 11(2), 171.

    Fomenko I, Durst M, & Balaban D. (2006). Robust regression for high throughput drug screening.
    *Computer Methods and Programs in Biomedicine*, 82(1), 31-37.

    Inderjit, Streibig JC, & Olofsdotter M. (2002). Joint action of phenolic acid mixtures and its significance in
    allelopathy research. *Physiologia Plantarum*, 114(3), 422-428.

    Lim C, Sen PK, & Peddada SD. (2013). Robust nonlinear regression in applications.
    *Journal of the Indian Society of Agricultural Statistics*. Indian Society of Agricultural Statistics, 67(2), 215.

    Ritz C, Baty F, Streibig JC, & Gerhard D. (2015). Dose-response analysis using R. *PloS One*, 10(12), e0146021.
    """
    # Processing inputs
    r = prep_vector(response, name='response')             # Convert to NumPy array
    d = prep_vector(dose, name='dose', n_obs=r.shape[0])   # Convert to NumPy array
    d = np.where(d == 0, 1e-9, d)                          # Removing dose of zero
    e_0 = theta[0]                                         # Minimum effect parameter
    e_max = theta[1]                                       # Max effect parameter
    e_50 = theta[2]                                        # 50% max effect parameter
    steep = theta[3]                                       # Steepness parameter

    # Creating variables for computations
    rho = (d / e_50) ** steep                          # Shorthand for rho
    rhat = e_0 + (e_max - e_0) / (1 + rho)             # Predicted value of the response
    # This version does not work with autodiff. So, doing the np.where above instead
    # nested_log = np.log(X / e_50,                    # ... to avoid dose=0 issues only take log
    #                     where=0 < X)                 # ... where dose>0 (otherwise puts zero in place)
    nested_log = np.where(d > 0, np.log(d / e_50), 0)  # Handling when dose = 0
    residual = r - rhat

    # Outlier-robust function
    if robust is not None:                                       # Option for robust E-max model
        residual = robust_loss_functions(residual=residual,      # ... corresponding residual
                                         loss=robust, k=k)       # ... and specifications

    # Score functions of the log-logistic model
    llimit = 1 - 1/(1 + rho)                                     # Gradient for lower limit
    ulimit = 1 / (1 + rho)                                       # Gradient for upper limit
    ed50 = (e_max - e_0) * steep / e_50 * rho / (1 + rho)**2     # Gradient for ED50
    steepness = (e_max - e_0) * nested_log * rho / (1 + rho)**2  # Gradient for steepness
    deriv = np.array([llimit, ulimit, ed50, steepness])          # Stacking the gradients together

    # Returning stacked estimating equations
    return residual * deriv


def ee_loglogistic_ed(theta, dose, delta, lower, upper, ed50, steepness):
    r"""Estimating equation for the :math:`\delta`-effective dose with the 4 parameter log-logistic model.
    The estimating equation is

    .. math::

        \sum_{i=1}^n \left\{ \theta_z + \frac{\theta_m - \theta_z}{1 + (\theta_d / \theta_{50})^{\theta_s}} -
        \theta_m(1-\delta) - \theta_z \delta \right\} = 0

    where :math:`\theta_d` is the :math:`ED(\delta)`, and the other :math:`\theta` are from a log-logistic model. For
    proper uncertainty estimation, this estimating equation should be stacked with the log-logistic model.

    Parameters
    ----------
    theta : int, float
        Theta value corresponding to the ED(delta).
    dose : ndarray, list, vector
        1-dimensional vector of `n` dose values, used to construct correct shape for output (not used in the
        estimating function).
    delta : float
        The effective dose level of interest, ED(delta).
    lower : int, float
        Estimated parameter or pre-specified constant for the lower limit. This should be a pre-specified constant for
        both the 3PL and 2PL.
    upper : int, float
        Estimated parameter or pre-specified constant for the lower limit. This should be a pre-specified constant for
        the 2PL.
    ed50 : float
        Estimated parameter for the ED50 from the PL.
    steepness : float
        Estimated parameter for the steepness from the PL.

    Returns
    -------
    array :
        Returns a 1-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equations for ED25 with ``ee_loglogistic`` should be done similar to the following

    >>> from delicatessen import MEstimator
    >>> from delicatessen.data import load_inderjit
    >>> from delicatessen.estimating_equations import ee_loglogistic, ee_loglogistic_ed

    For demonstration, we use dose-response data from Inderjit et al. (2002), which can be loaded from ``delicatessen``
    directly.

    >>> d = load_inderjit()   # Loading array of data
    >>> resp_data = d[:, 0]   # Response data
    >>> dose_data = d[:, 1]   # Dose data

    Since there is a natural lower-bound of 0 for root growth, we set ``lower=0``. While a natural upper bound does not
    exist for this example, we set ``upper=8`` for illustrative purposes. Defining psi, or the stacked estimating
    equations

    >>> def psi(theta):
    >>>     lower = 0
    >>>     pl_model = ee_loglogistic(theta=[lower, ]+list(theta), dose=dose_data, response=resp_data)
    >>>     ed_25 = ee_loglogistic_ed(theta[3], dose=dose_data, delta=0.25,
    >>>                               lower=lower, upper=theta[0],
    >>>                               ed50=theta[1], steepness=theta[2])
    >>>     return np.vstack((pl_model,
    >>>                       ed_25,))

    Notice that the estimating equations are stacked in the order of the parameters in ``theta`` (the first 3 belong to
    3PL and the last belong to ED(25)).

    >>> estr = MEstimator(psi, init=[np.max(resp_data),
    >>>                              (np.max(resp_data)+np.min(resp_data)) / 2,
    >>>                              (np.max(resp_data)+np.min(resp_data)) / 2,
    >>>                              (np.max(resp_data)+np.min(resp_data)) / 2])
    >>> estr.estimate(solver='lm')

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Inspecting the parameter estimates

    >>> estr.theta[0]    # upper limit
    >>> estr.theta[1]    # ED(50)
    >>> estr.theta[2]    # steepness
    >>> estr.theta[3]    # ED(25)

    References
    ----------
    Ritz C, Baty F, Streibig JC, & Gerhard D. (2015). Dose-response analysis using R. *PloS One*, 10(12), e0146021.

    An H, Justin TL, Aubrey GB, Marron JS, & Dittmer DP. (2019). dr4pl: A Stable Convergence Algorithm for the 4
    Parameter Logistic Model. *R J.*, 11(2), 171.

    Inderjit, Streibig JC, & Olofsdotter M. (2002). Joint action of phenolic acid mixtures and its significance in
    allelopathy research. *Physiologia Plantarum*, 114(3), 422-428.
    """
    d = prep_vector(dose, name='dose')               # Convert to NumPy array

    # Logic for whether curve increases or decreases
    if steepness < 0:
        level = upper*delta - lower*(1-delta)
    else:
        level = upper*(1-delta) - lower*delta

    rho = (theta / ed50) ** steepness                # Theta is the corresponds ED(alpha) value
    response = lower + (upper - lower) / (1 + rho)   # Formula for the response
    ed_delta = response - level                      # Effective dose
    return np.ones(d.shape[0]) * ed_delta            # Return estimating equation
