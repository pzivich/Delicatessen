#####################################################################################################################
# Estimating functions for regression models
#####################################################################################################################

import warnings
import numpy as np

from delicatessen.errors import check_penalty_shape
from delicatessen.utilities import (logit, inverse_logit, identity,
                                    robust_loss_functions,
                                    additive_design_matrix,
                                    digamma, polygamma, standard_normal_cdf, standard_normal_pdf)
from delicatessen.estimating_equations.processing import prep_vector, prep_matrix, generate_weights

#################################################################
# Basic Regression Estimating Equations


def ee_regression(theta, X, y, model, weights=None, offset=None):
    r"""Estimating equation for regression. Options include: linear, logistic, and Poisson regression. The general
    estimating equation is

    .. math::

        \sum_{i=1}^n \left\{ Y_i - g(X_i^T \theta) \right\} X_i = 0

    where :math:`g` indicates a transformation function. For linear regression, :math:`g` is the identity function.
    Logistic regression uses the inverse-logit function, :math:`\text{expit}(u) = 1 / (1 + \exp(u))`. Finally, Poisson
    regression is :math:`\exp(u)`.

    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented by ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_regression

    Some generic data to estimate the regression models

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['X'] = np.random.normal(size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y1'] = 0.5 + 2*data['X'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['X'] - 1*data['Z']), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(0.5 + 2*data['X'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    To start, we will demonstrate linear regression for the outcome ``Y1``. Defining psi, or the stacked estimating
    equations

    >>> def psi(theta):
    >>>     return ee_regression(theta=theta, X=data[['C', 'X', 'Z']], y=data['Y1'], model='linear')

    Calling the M-estimator (note that ``init`` requires 3 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Next, we can estimate the parameters for a logistic regression model as follows

    >>> def psi(theta):
    >>>         return ee_regression(theta=theta, X=data[['C', 'X', 'Z']], y=data['Y2'], model='logistic')

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Finally, we can estimate the parameters for a Poisson regression model as follows

    >>> def psi(theta):
    >>>         return ee_regression(theta=theta, X=data[['C', 'X', 'Z']], y=data['Y3'], model='poisson')

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Boos DD, & Stefanski LA. (2013). M-estimation (estimating equations). In Essential Statistical Inference
    (pp. 297-337). Springer, New York, NY.
    """
    # Preparation of input shapes and object types
    X, y, beta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=offset)

    # Determining transformation function to use for the regression model
    transform = _model_transform_(model=model)    # Looking up corresponding transformation
    pred_y = transform(np.dot(X, beta) + offset)  # Generating predicted values via speedy matrix calculation

    # Allowing for a weighted linear model
    w = generate_weights(weights=weights, n_obs=X.shape[0])

    # Output b-by-n matrix
    return w*((y - pred_y) * X).T           # Return weighted regression score function


def ee_glm(theta, X, y, distribution, link, hyperparameter=None, weights=None, offset=None):
    r"""Estimating equation for regression with a generalized linear model. Unlike ``ee_regression``, this functionality
    supports generic distribution and link specifications. The general estimating equation for the outcome :math:`Y_i`
    with the design matrix :math:`X_i`

    .. math::

        \sum_{i=1}^n \left\{ Y_i - g^{-1}(X_i^T \theta) \right\} \times \frac{D(\theta)}{v(\theta)} X_i = 0

    where :math:`g` is the link function, :math:`g^{-1}` is the inverse link function, :math:`D(\theta)` is the
    derivative of the inverse link function by :math:`\theta`, and :math:`v(\theta)` is the variance function for the
    specified distribution.

    Note
    ----
    Some distributions (i.e., negative-binomial, gamma) involve additional parameters. These are estimated using
    additional parameter-specific estimating equations.


    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented by ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    distribution : str
        Distribution for the generalized linear model. Options are:
        ``'normal'`` (alias: ``gaussian``),
        ``'binomial'`` (aliases: ``bernoulli``, ``bin``),
        ``'poisson'``,
        ``'gamma'``,
        ``'inverse_normal'`` (alias: ``inverse_gaussian``),
        ``'negative_binomial'`` (alias: ``nb``),
        and ``'tweedie'``.
    link : str
        Link function for the generalized linear model. Options are:
        ``identity``,
        ``log``,
        ``logistic`` (alias: ``logit``),
        ``probit``,
        ``cauchit`` (alias: ``cauchy``),
        ``loglog``,
        ``cloglog``,
        ``inverse``,
        and ``square_root`` (alias: ``sqrt``).
    hyperparameter : None, int, float
        Hyperparameter specification. Default is ``None``. This option is only used by the tweedie distribution. It is
        ignored by all other distributions.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Note
    ----
    Link and distribution combinations are not checked for their validity. Some pairings may not converge or may
    produce nonsensical results. Please check the distribution-link combination you are using is valid.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_glm`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_glm

    Some generic data to estimate the regression models

    >>> d = pd.DataFrame()
    >>> d['X'] = [1, -1, 0, 1, 2, 1, -2, -1, 0, 3, -3, 1, 1, -1, -1, -2, 2, 0, -1, 0]
    >>> d['Z'] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    >>> d['Y1'] = [1, 2, 4, 5, 2, 3, 1, 1, 3, 4, 2, 3, 7, 8, 2, 2, 1, 4, 2, 1]
    >>> d['Y2'] = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0]
    >>> d['C'] = 1
    >>> X = d[['C', 'X', 'Z']]  # design matrix used hereafter

    To start, we will demonstrate a GLM with a normal distribution and identity link. This GLM is equivalent to linear
    regression. Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_glm(theta, X=X, y=d['Y1'],
    >>>                   distribution='normal', link='identity')

    Calling the M-estimator (note that ``init`` requires 3 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Next, we will show a GLM with a binomial distribution and log link. This GLM can be used for binary data and
    estimates log risk ratios. So, one may prefer this model for interpretability over logistic regression (GLM with
    binomial distribution and logit link).

    >>> def psi(theta):
    >>>     return ee_glm(theta, X=X, y=d['Y2'],
    >>>                   distribution='binomial', link='log')

    Calling the M-estimator (note that ``init`` requires 3 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[-0.9, 0., 0.,])
    >>> estr.estimate()

    Notice that the root-finding solution may go off to weird places if bad starting values are given for the
    log-binomial GLM. This is because the log-binomial GLM is not bounded. Providing starting values close to the truth
    (or changing link functions) can help alleviate these issues. Other variations for binomial distribution link
    functions that are bounded include: ``logit``, ``cauchy``, ``probit``, or ``loglog``.

    The negative-binomial and gamma distributions for GLM have an additional parameter that is estimated. Therefore,
    both of these distribution specifications require ``X.shape[1] + 1`` input starting values. Here, we illustrate
    a gamma distribution and log link GLM

    >>> def psi(theta):
    >>>     return ee_glm(theta, X=X, y=d['Y1'],
    >>>                   distribution='gamma', link='log')

    Calling the M-estimator (note that ``init`` requires 4 values, since ``X.shape[1]`` is 3 and the gamma distribution
    has an additional parameter).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0.])
    >>> estr.estimate()

    Note that delicatessen appropriately incorporates the estimation of the additional parameter for the
    negative-binomial and gamma distributions. This is unlike some statistical software that estimates this parameter
    but does *not* incorporate the uncertainty in estimation of that parameter. This may explain differences you
    encounter across software (and the delicatessen implementation is to be preferred, as it is a more honest
    expression of the uncertainty).

    Finally, the tweedie distribution for GLM is a generalization of the Poisson and gamma distributions. Unlike the
    negative-binomial and gamma distributions, there is a fixed (i.e., not estimated) hyperparameter bounded to be
    :math:`>0`. When the tweedie distribution hyperparameter is set to 1, it is equivalent to the Poisson distribution.
    When the tweedie distribution hyperparameter is set to 2, it is equivalent to the gamma distribution. When the
    tweedie distribution hyperparameter is set to 3, it is equivalent to the inverse-normal distribution. However, the
    tweedie distribution hyperparameter can be specified for any values. Here, we illustrate the tweedie distribution
    that is between a Poisson and gamma distribution.

    >>> def psi(theta):
    >>>     return ee_glm(theta, X=X, y=d['Y1'],
    >>>                   distribution='tweedie', link='log',
    >>>                   hyperparameter=1.5)

    Calling the M-estimator (note that ``init`` requires 3 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.])
    >>> estr.estimate()

    Notice that the tweedie distribution does not estimate an additional parameter, unlike the gamma distribution GLM
    described previously.

    References
    ----------
    Boos DD, & Stefanski LA. (2013). M-estimation (estimating equations). In Essential Statistical Inference
    (pp. 297-337). Springer, New York, NY.

    Hilbe JM. (2011). *Negative Binomial Regression*. Cambridge University Press.

    Nakashima E. (1997). Some methods for estimation in a Negative-Binomial model.
    *Annals of the Institute of Statistical Mathematics*, 49, 101-115.
    """
    distribution = distribution.lower()
    if distribution in ['gamma', 'negative_binomial', 'nb']:
        beta, alpha = theta[:-1], np.exp(theta[-1])
    else:
        beta = theta
        alpha = None

    # Preparation of input shapes and object types
    X, y, beta, offset = _prep_inputs_(X=X, y=y, theta=beta, penalty=None, offset=offset)

    # Transforming data for score equations
    betaX = np.dot(X, beta) + offset                                   # Compute (X * B)
    pred_y, deriv = _inverse_link_(betax=betaX, link=link)             # Compute g^{-1}(X * B), d/dB g^{-1}(X * B)
    variance = _distribution_variance_(dist=distribution, mu=pred_y,   # Compute v(g^{-1}(X * B))
                                       hyperparameter=hyperparameter,  # ... hyperparameter for tweedie distribution
                                       alpha=alpha)                    # ... hyperparameter for negative-binomial

    # Allowing for a weighted generalized linear model
    w = generate_weights(weights=weights, n_obs=X.shape[0])            # Compute the corresponding weight vector

    # Generic score functions for GLM
    ee_beta = w*((y - pred_y) * deriv / variance * X).T

    # Additional processing of regression models with additional parameters
    if distribution == 'gamma':                                                          # Gamma model
        ee_alpha = w*((1 - y / pred_y) + np.log(alpha * y / pred_y) - digamma(alpha)).T  # ... nuisance for gamma
        return np.vstack([ee_beta, ee_alpha])                                            # ... return stacked EE
    elif distribution in ['negative_binomial', 'nb']:                                    # Negative Binomial model
        p1 = - alpha ** -2 * polygamma(0, y + 1 / alpha)                                 # ... breaking equation into
        p2 = alpha ** -2 * polygamma(0, 1 / alpha)                                       # ... simpler pieces
        p3 = y / (alpha ** 2 * pred_y + alpha)
        p4 = - (alpha*pred_y / (alpha*pred_y + 1) + np.log(1 / (alpha*pred_y + 1))) / alpha**2
        ee_alpha = w*(p1 + p2 + p3 + p4).T
        return np.vstack([ee_beta, ee_alpha])                                            # ... return stacked EE
    else:                                                                                # All other models
        return ee_beta                                                                   # ... only beta EE


def ee_mlogit(theta, X, y, weights=None, offset=None):
    r"""Estimating equation for multinomial logistic regression. This estimating equation functionality supports
    unranked categorical outcome data, unlike ``ee_regression`` and ``ee_glm``.

    Unlike the other regression estimating equations, ``ee_mlogit`` expects a matrix of indicators for each possible
    value of ``y``, with the first column being used as the referent category. In other words, the outcome variable is
    a matrix of dummy variables that includes the reference.
    The estimating equation for column :math:`r` of the indicator variable :math:`Y_{r}` of a :math:`Y` with :math:`k`
    unique categories is

    .. math::

        \sum_{i=1}^n \left\{ Y_{r,i} - \frac{\exp(X_i^T \theta_r)}{1 + \sum_{j=2}^{k} \exp(X_i^T \theta_j)}  \right\}
        X_i = 0

    where :math:`\theta_r` are the coefficients correspond to the log odds ratio comparing :math:`Y_r` to all other
    categories of :math:`Y`. Here, :math:`\theta` is a 1-by-(`b` :math`\times` (`k`-1)) array, where `b` is the distinct
    covariates included as part of ``X``. So, the stack of estimating equations consists of (`k`-1) estimating
    equations of the dimension :math:`X_i`. For example, if X is a 3-by-`n` matrix and :math:`Y` has three unique
    categories, then :math:`\theta` will be a 1-by-6 array.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` :math:`\times` (`k`-1) values. Therefore, initial values should consist of
        the same number as the number of columns present in the design matrix for each category of the outcome matrix
        besides the reference.
    X : ndarray, list, vector
        2-dimensional design matrix of `n` observed covariates for `b` variables.
    y : ndarray, list, vector
        2-dimensional indicator matrix of `n` observed outcomes.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a (`b` :math:`\times` (`k`-1))-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_mlogit

    Some generic data to estimate a multinomial logistic regression model

    >>> d = pd.DataFrame()
    >>> d['W'] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    >>> d['Y'] = [1, 1, 1, 1, 2, 2, 3, 3, 3, 1, 2, 2, 3, 3]
    >>> d['C'] = 1

    First, notice that ``Y`` needs to be pre-processed for use with ``ee_mlogit``. To prepare the data, we need to
    convert ``d['Y']`` into a matrix of indicator variables. We can do this manually by

    >>> d['Y1'] = np.where(d['Y'] == 1, 1, 0)
    >>> d['Y2'] = np.where(d['Y'] == 2, 1, 0)
    >>> d['Y3'] = np.where(d['Y'] == 3, 1, 0)

    This can also be accomplished with ``pd.get_dummies(d['Y'], drop_first=False)``.

    For the reference category, we want to have ``Y=1`` as the reference. Therefore, ``Y1`` will be the first column in
    ``y``. The pair of matrices are

    >>> y = d[['Y1', 'Y2', 'Y3']]
    >>> X = d[['C', 'W']]

    Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_mlogit(theta, X=X, y=y)

    Calling the M-estimator (note that ``init`` requires 4 values, since ``X.shape[1]`` is 2 and ``y.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0.])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Here, the first two values of ``theta`` correspond to ``Y2`` and the last two values of ``theta`` correspond to
    ``Y3``.

    A weighted multinomial logistic regression can be implemented by specifying the ``weights`` argument. An offset can
    be added by specifying the ``offset`` argument.

    References
    ----------
    Kwak C & Clayton-Matthews A. (2002). Multinomial logistic regression. *Nursing Research*, 51(6), 404-410.
    """
    # Preparation of input shapes and object types
    X, y, theta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=offset, y_shape='matrix')
    w = generate_weights(weights=weights, n_obs=X.shape[0])          # Compute the corresponding weight vector

    # Setting up parameters for later use
    n_y_vals = y.shape[1]                             # Number of categories in Y
    n_x_vals = X.shape[1]                             # Number of columns / predictors in X
    n_params = theta.shape[0]                         # Number of parameters provided
    denom = 1                                         # Default value for denominator
    exp_pred_y = []                                   # Storage for the expected values of Y
    efuncs = []                                       # Storage for the stacked estimating functions
    start_index = 0                                   # Starting index for looping over beta for all Y categories

    # Checking that shapes agree to prevent user headaches
    if (n_y_vals-1) * n_x_vals != theta.shape[0]:
        raise ValueError("There is a mismatch in the number of provided parameters, " + str(n_params)
                         + ", and the number of parameters for " + str(n_y_vals) + " columns of Y and "
                         + "a design matrix with " + str(n_x_vals) + " columns. There should be "
                         + str((n_y_vals-1) * n_x_vals) + " parameters.")

    # Computing the overall denominator for the multinomial logistic model
    for i in range(1, n_y_vals):                      # Looping over all columns of Y
        end_index = start_index + n_x_vals            # ... get the current end_index
        beta_i = theta[start_index: end_index]        # ... grab the corresponding beta's for Y column
        pred_y = np.exp(np.dot(X, beta_i) + offset)   # ... generate predicted value of Y column
        exp_pred_y.append(pred_y)                     # ... store the particular predicted values for Y
        denom = denom + pred_y                        # ... update the denominator with summation
        start_index = end_index                       # ... update start_index to current end_index

    # Computing the stacked estimating equations for each column of Y
    yhat_ref = y[:, 0][:, None] - 1/denom                          # Compute the residual for the reference Y
    for i in range(1, n_y_vals):                                   # Looping over all columns of Y
        y_reshape = y[:, i][:, None]                               # ... extract and reshape current Y indicator
        yhat_i = yhat_ref + (y_reshape - exp_pred_y[i-1]/denom)    # ... get residuals for current Y versus reference Y
        residual = w*(yhat_i*X).T                                  # ... expanding residuals by design matrix
        efuncs.append(residual)                                    # ... store the current residuals

    # Output b-by-n matrix
    return np.vstack(efuncs)


def ee_beta_regression(theta, X, y, weights=None, offset=None):
    r"""Estimating equation for a beta regression model. This estimating equation functionality supports outcome data,
    bounded within :math:`(0,1)`. Here, the mean–precision parameterization of beta regression is used, with the
    parameters for the beta distribution defined as

    .. math::

        \alpha = \mu \phi, \qquad
        \beta = (1 - \mu) \phi, \qquad
        \phi > 0

    where :math:`\mu = g^{-1}(X_i \eta^T)` is the regression model and :math:`g^{-1}` is the inverse link function.
    The corresponding estimating equation for beta regression are

    .. math::

        \sum_{i=1}^n
        \begin{bmatrix}
            \mu (1-\mu) \phi \left\{ \text{logit}(Y) - \dot{\gamma}(\mu \phi) + \dot{\gamma}((1-\mu)\phi)\right\}
            X_i^T \\
            \dot{\gamma}(\phi) - \mu \dot{\gamma}(\mu\phi) + (1-\mu)\dot{\gamma}((1-\mu)\phi)
            + \mu \log(Y_i) (1-\mu)\log(1-y)
        \end{bmatrix}
        = 0

    where :math:`\dot{\gamma}` denotes the digamma function. Here, :math:`\theta` is a 1-by-(`b` :math:`+` 1) array,
    where `b` is the distinct covariates included as part of ``X``. For example, if X is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-4 array.


    Parameters
    ----------
    theta : array
        Theta in this case consists of `b`+1 values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented by ``[0., ] * X.shape[1] +[0., ]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a (b+1)-by-n NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_beta_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_beta_regression

    Some generic data to estimate a beta regression model with

    >>> d = pd.DataFrame()
    >>> d['W'] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    >>> d['Y'] = [0.1, 0.2, 0.7, 0.11, 0.3, 0.4, 0.65, 0.01, 0.14, 0.9, 0.8, 0.56, 0.99, 0.82]
    >>> d['C'] = 1

    >>> y = d['Y']
    >>> X = d[['C', 'W']]

    Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_beta_regression(theta, X=X, y=y)

    Calling the M-estimator (note that ``init`` requires 4 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0.])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Here, the first three values of ``theta`` correspond to the regression and the last value of ``theta`` corresponds
    to the precision parameter (on the natural log scale).

    Weighted beta regression can be implemented by specifying the ``weights`` argument. An offset can be added by
    specifying the ``offset`` argument.

    References
    ----------
    Ferrari S, & Cribari-Neto F. (2004). Beta regression for modelling rates and proportions.
    *Journal of Applied Statistics*, 31(7), 799-815.
    """
    # Preparation of input shapes and object types
    X, y, theta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=offset, y_shape='vector')
    w = generate_weights(weights=weights, n_obs=X.shape[0])            # Compute the corresponding weight vector
    beta = theta[:-1]                                                  # Pull out the regression model coefficients
    phi = np.exp(theta[-1])                                            # Exponentiate dispersal parameter
    y = y[:, None]                                                     # Reshape the y vector for later calculations

    # Processing some variables for later
    yhat = inverse_logit(np.dot(X, beta) + offset)                     # Predicted value of Y
    logit_y = logit(y)                                                 # Logistic transformation for observed Y
    resid = logit_y - digamma(yhat * phi) + digamma((1 - yhat) * phi)  # Residual between Y and Y-hat

    # Estimating function for regression coefficients, beta
    ef_mean = w * (X * yhat * (1-yhat) * phi * resid).T

    # Estimating function for precision parameter, phi
    ef_prc = w * (digamma(phi) - yhat * digamma(yhat*phi)
                  - (1 - yhat)*digamma((1 - yhat)*phi) + yhat*np.log(y)
                  + (1 - yhat) * np.log(1 - y)).T

    # Returning stacked estimating functions
    return np.vstack([ef_mean, ef_prc])


def ee_tobit(theta, X, y, lower=None, upper=None, weights=None, offset=None):
    r"""Estimating equation for linear regression with censored outcomes. This estimating equations implements Tobit
    regression (Type I), which can be used for outcomes that are left or right censored. This data arises commonly with
    biological measurements that have limits of detection. The general estimating equation is

    .. math::

        \sum_{i=1}^n \left\{
        I(Y_l = Y_i) \frac{\phi(\hat{Y}_i)}{\sigma \Phi(\hat{Y}_i)} +
        I(Y_l \le Y_i \le Y_u) \frac{Y_{i} - \bar{Y_i}}{\sigma^2} +
        I(Y_u = Y_i) \frac{\phi(\check{Y}_i)}{(1 - \Phi(\check{Y}_i))\sigma} +
        \right\} X_i = 0

    where `Y_l` is the lower limit, `Y_u` is the upper limit,
    `\hat{Y_i} = X_i^T \beta`,
    :math:`\hat{Y}_i = (Y_l - \bar{Y_i})/\sigma`,
    :math:`\check{Y}_i = (Y_u - \bar{Y_i})/\sigma`,
    :math:`\phi` is the standard normal probability density function,
    and :math:`\Phi` is the standard normal cumulative density function.
    As seen in this estimating equation, the overall variance of the outcomes also needs to be estimated for the Tobit
    model. This additional parameter is estimated with censored observations using the following equation

    .. math::

        \sum_{i=1}^n \left\{
        -I(Y_l = Y_i) \frac{\hat{Y}_i \phi(\hat{Y}_i)}{\sigma \Phi(\hat{Y}_i)} +
        I(Y_l \le Y_i \le Y_u) \left(\frac{1}{\sigma} + \frac{(Y_i - \bar{Y_i})^2}{\sigma^3} \right) +
        I(Y_u = Y_i) \frac{\check{Y}_i \phi(\check{Y}_i)}{\sigma \Phi(\check{Y}_i)}
        \right\} X_i = 0

    Note
    ----
    For computational purposes, the input parameter for :math:`\sigma` is actually :math:`\log(\sigma)`, which avoids
    introduction of non-positive values.


    So, :math:`\theta = (\beta, \log(\sigma))` which is a 1-by-(`b`+1) array, where `b` is the dimension of ``X``. For
    example, if ``X`` is a 3-by-`n` matrix, then :math:`\theta` will be a 1-by-4 array. The code is general to allow
    for an arbitrary number of elements in ``X``.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` :math:`\times` (`k`-1) values. Therefore, initial values should consist of
        the same number as the number of columns present in the design matrix for each category of the outcome matrix
        besides the reference.
    X : ndarray, list, vector
        2-dimensional design matrix of `n` observed covariates for `b` variables.
    y : ndarray, list, vector
        2-dimensional indicator matrix of `n` observed outcomes.
    lower : float, int, None, optional
        Lower limit of the measurement. Default is ``None``, which corresponds to ``-np.inf``.
    upper : float, int, None, optional
        Upper limit of the measurement. Default is ``None``, which corresponds to ``np.inf``.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a (`b`+1)-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_tobit`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_tobit

    Some generic data to estimate the regression model

    >>> n = 500
    >>> d = pd.DataFrame()
    >>> d['X'] = np.random.normal(size=n)
    >>> d['Z'] = np.random.normal(size=n)
    >>> d['Y'] = 0.5 + 2*d['X'] - d['Z'] + np.random.normal(loc=0, size=n)
    >>> d['Yc'] = np.clip(d['Y'], a_min=-2, a_max=3)
    >>> d['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression. Here, we observe ``Yc`` which
    are the censored observations. Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_tobit(theta=theta, X=d[['C', 'X', 'Z']], y=d['Yc'], lower=-2, upper=3)

    Calling the M-estimator (note that ``init`` requires 4 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(psi, init=[np.mean(d['Yc']), 0, 0, 0])
    >>> estr.estimate()

    Inspecting the estimated parameters

    >>> estr.theta[:-1]  # beta, or model coefficients
    >>> estr.theta[-1]   # log(sigma), or the log of the variance of Y

    For data that is only censored in one direction (left or right censoring), only the lower or upper limit should be
    specified. Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Amemiya, T. (1984). Tobit models: A survey. *Journal of Econometrics*, 24(1-2), 3-61.

    Tobin, J. (1958). Estimation of relationships for limited dependent variables. *Econometrica*, 26(1), 24-36.
    """
    # Preparation of input shapes and object types
    X, y, theta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=offset)
    w = generate_weights(weights=weights, n_obs=X.shape[0])  # Compute the corresponding weight vector
    beta = theta[:-1]                                        # Pull out the regression model coefficients
    sigma = np.exp(theta[-1])                                # Exponentiate dispersal parameter

    # Setup terms for estimating functions
    yhat = np.dot(X, beta) + offset                          # Predicted value of the outcome from regression
    resid = y - yhat                                         # Computing the regression residual

    # Setting up details for the censored observations
    if lower is not None:                                    # If a lower limit is provided by the user
        lcensor = np.where(y <= lower, 1, 0)                 # ... indicator if left censored
        scaled_yl = (lower - yhat) / sigma                   # ... scaling distance from lower limit by SD
        pdf_lower = standard_normal_pdf(scaled_yl)           # ... compute from PDF
        cdf_lower = standard_normal_cdf(scaled_yl)           # ... compute from CDF
        cdf_lower = np.clip(cdf_lower, 1e-14, None)          # ... clip CDF since divisor to prevent issues due to far
        lambda_lower = pdf_lower / cdf_lower                 # ... computing contribution for observation
    else:                                                    # Otherwise when no lower limit is specified
        lower = -np.inf                                      # ... manually set lower limit to -infinity
        lcensor = 0                                          # ... no observations are left censored
        lambda_lower = 0                                     # ... placeholder (zeroed out later)
        scaled_yl = 1                                        # ... placeholder (zeroed out later)
    if upper is not None:                                    # If an upper limit is provided by the user
        rcensor = np.where(y >= upper, 1, 0)                 # ... indicator if right censored
        scaled_yu = (upper - yhat) / sigma                   # ... scaling distance from upper limit by SD
        pdf_upper = standard_normal_pdf(scaled_yu)           # ... compute from PDF
        cdf_upper = standard_normal_cdf(scaled_yu)           # ... compute from CDF
        cdf_upper = np.clip(1 - cdf_upper, 1e-14, None)      # ... clip 1-CDF since divisor to prevent issues
        lambda_upper = pdf_upper / cdf_upper                 # ... computing contribution for observation
    else:                                                    # Otherwise when no upper limit is specified
        upper = np.inf                                       # ... manually set upper limit to infinity
        rcensor = 0                                          # ... no observations are right censored
        lambda_upper = 0                                     # ... placeholder (zeroed out later)
        scaled_yu = 1                                        # ... placeholder (zeroed out later)
    ucensor = (1 - lcensor)*(1 - rcensor)                    # Indicator if in the uncensored region

    # Error checking for the upper and lower limits
    if lower >= upper:
        raise ValueError("The lower limit must be less than the upper limit")
    if np.any(np.where(y < lower, 1, 0)):
        raise ValueError("There are observations with outcome values below the "
                         "specified lower limit of detection. "
                         "This should not occur for the Tobit model.")
    if np.any(np.where(y > upper, 1, 0)):
        raise ValueError("There are observations with outcome values above the "
                         "specified lower limit of detection. "
                         "This should not occur for the Tobit model.")

    # Regression score
    ef_treg = w*((                                                          # Regression coefficients
                  lcensor*(-lambda_lower / sigma) +                         # ... contribution for left censored
                  ucensor*(resid / sigma**2) +                              # ... contribution for uncensored
                  rcensor*(lambda_upper / sigma)                            # ... contribution for right censored
                  )*X).T

    # Variance score
    ef_sigma = w*(                                                          # Variance estimate
                  (lcensor*(-scaled_yl * lambda_lower / sigma)).ravel() +   # ... contribution for left censored
                  (ucensor*(-1/sigma + resid**2 / sigma**3)).ravel() +      # ... contribution for uncensored
                  (rcensor*(scaled_yu * lambda_upper / sigma)).ravel())     # ... contribution for right censored

    # Returning stacked estimating functions
    return np.vstack([ef_treg, ef_sigma])


def ee_expectile_regression(theta, X, y, model, tau=0.5, weights=None, offset=None):
    r"""Estimating equations for expectile regression. Expectile regression is a generalization of linear (and
    non-linear) mean regression models for other parts of the distributions. These other parts are referred to as
    'expectiles', which are analogous to (but not the same as) quantiles. Expectile regression is implemented through
    an asymmetric weight, :math:`\tau` on the negative and positive residuals. The general estimating equation is

    .. math::

        \sum_{i=1}^n \omega_i \times \left\{ Y_i - g(X_i^T \theta) \right\} X_i = 0

    where :math:`g` indicates a transformation function. Here, :math:`g` is the identity function for linear,
    inverse-logit function, :math:`\text{expit}(u) = 1 / (1 + \exp(u))`, for logistic, and :math:`\exp(u)` for Poisson.
    The parameters are :math:`\theta`, which is a 1-by-`b` array corresponding to the coefficients in the regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array.

    Here, :math:`\omega_i` are the asymmetric weights, where a weight of :math:`\tau` is assigned when the residual of
    an observation is above 0 and :math:`1 - \tau` otherwise. Note that :math:`0 < \tau < 1` for expectile regression.
    While related to quantiles (and thus quantile regression), there are distinctions. Expectile regression is less
    straightforward to interpret, but it is computationally convenient to compute due to it retaining the L2 loss
    function. See the references for further details.

    Note
    ----
    At :math:`\tau = 0.5`, expectile regression is equivalent to regression for the mean.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented by ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    tau : float, optional
        Asymmetric weight for expectile regression. This parameter controls which of the expectiles is being estimated.
        Default is ``0.5``, which defaults to linear regression. Note that :math:`0 < \tau < 1`.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_expectile_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_expectile_regression

    Some generic data to estimate the regression models

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['X'] = np.random.normal(size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y'] = 0.5 + 2*data['X'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    >>> X_mat = data[['C', 'X', 'Z']]
    >>> y = data['Y']

    To start, we will demonstrate expectile regression for the continuous outcome ``Y``. Defining psi, or the stacked
    estimating equations

    >>> def psi(theta):
    >>>     return ee_expectile_regression(theta=theta, X=X_mat, y=y, model='linear', tau=0.5)

    Calling the M-estimator (note that ``init`` requires 3 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    This previous specification was the same as linear regression. Now we will estimate the 0.75 expectile

    >>> def psi(theta):
    >>>         return ee_expectile_regression(theta=theta, X=X_mat, y=y, model='linear', tau=0.75)

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Newey WK, & Powell JL. (1987). Asymmetric least squares estimation and testing. *Econometrica*, 55(4), 819-847.

    Waltrup LS, Sobotka F, Kneib T, & Kauermann G. (2015). Expectile and quantile regression—David and Goliath?.
    *Statistical Modelling*, 15(5), 433-456.
    """
    # Input checking for expectile requested
    if not 0 < tau < 1:
        raise ValueError("Expectile regression is only defined for values of tau within the interval (0,1). The "
                         "specified tau, " + str(tau) + ", lies outside this interval.")

    # Preparation of input shapes and object types
    X, y, beta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=offset)

    # Applying transformation function for corresponding model
    transform = _model_transform_(model=model)    # Looking up corresponding transformation
    pred_y = transform(np.dot(X, beta) + offset)  # Generating predicted values via speedy matrix calculation
    residual = y - pred_y                         # Residual from regression model

    # Asymmetric weight for corresponding expectile
    asym_w = np.where(residual >= 0, tau, 1 - tau)

    # Apply optional user-specified weights
    if weights is not None:
        w = generate_weights(weights=weights, n_obs=X.shape[0])
        asym_w = asym_w * w[:, None]

    # Output b-by-n matrix
    return (asym_w * residual * X).T              # Return weighted expectile regression score function


def ee_cbps(theta, X, y, weights=None, balance_to=None):
    r"""Estimating equation for the balance condition of the Covariate Balancing Propensity Scores (CBPS). Only binary
    outcomes, and thus a logistic model, is supported. The estimating equations for the full study sample balance
    condition are

    .. math::

        \sum_{i=1}^n
        \begin{bmatrix}
            \left\{ \frac{Y_i}{\hat{Y}_i} - \frac{1-Y_i}{1-\hat{Y}_i} \right\} X_i
        \end{bmatrix}
        = 0

    where :math:`Y` is the dependent variable, math:`W` is the set of independent varaibles, and
    :math:`\hat{Y}_i = expit(X_i^T \theta)`. Note that is equation balances the :math:`Y=1` and :math:`Y=0` groups so
    that the mean of each variable in :math:`X_i` matches the overall mean of the population. Another balance condition
    is to have the :math:`Y=0` group match the means of :math:`X_i` of the :math:`Y=1` group. This estimating equation
    is

    .. math::

        \sum_{i=1}^n
        \begin{bmatrix}
            \left\{ Y_i - \frac{(1-Y_i) \hat{Y}_i}{1-\hat{Y}_i} \right\} X_i
        \end{bmatrix}
        = 0

    A similar analog can be used to have the :math:`Y=1` group match the means of :math:`X_i` of the :math:`Y=0` group.

    From any of these balancing conditions, the propensity scores can then be computed as :math:`expit(X_i^T \theta)`.
    Those propensity scores can then be used to construct inverse probability weights (when balancing to the overall),
    or inverse odds weights (when balancing to the other group).

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented by ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    balance_to : None, int, optional
        Specification of which value of ``y`` for the balance condition. Default is ``None``, which balances to the
        overall study sample. Other available options are ``1`` which balances to ``y=1`` and ``0`` which balances to
        ``y=0``.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation with ``ee_cbps`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_cbps
    >>> from delicatessen.utilities import inverse_logit

    Some generic data to estimate the regression models

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['X'] = np.random.normal(size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['X'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations for the overall balancing condition

    >>> def psi(theta):
    >>>     return ee_cbps(theta=theta, X=data[['C', 'X', 'Z']], y=data['Y'])

    Calling the M-estimator (note that ``init`` requires 3 values, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    The propensity score from the CBPS can be computed via

    >>> ps = inverse_logit(np.dot(data[['C', 'X', 'Z']], estr.theta))

    These can then be transformed into inverse probability weights as follows

    >>> ipw = (data['Y'] == 1) / ps + (data['Y'] == 0) / (1-ps)

    If you are interested in estimating the average causal effect, the ``ee_ipw_cbps`` function provides an easy-to-use
    interface that automates this process for you. See that function's documentation for further details.

    To balance values to the observations with :math:`Y=1`, the estimating equations are instead

    >>> def psi(theta):
    >>>     return ee_cbps(theta=theta, X=data[['C', 'X', 'Z']], y=data['Y'], balance_to=1)
    >>>
    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Constructing weights differs a bit in this context. Here, we construct odds weights for the observations with
    :math:`Y=0`, which can be done as follows

    >>> ps = inverse_logit(np.dot(data[['C', 'X', 'Z']], estr.theta))
    >>> iow = (data['Y'] == 1) + (data['Y'] == 0) * ps / (1-ps)

    For balancing to :math:`Y=0`, the roles are simply flipped. A weighted CBPS model can be estimated by specifying
    the optional ``weights`` argument.

    References
    ----------
    Imai K & Ratkovic M. (2014). Covariate balancing propensity score.
    *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 76(1), 243-263.

    Wyss R, Ellis AR, Brookhart MA, Girman CJ, Jonsson-Funk M, LoCasale R, & Stürmer T. (2014). The role of prediction
    modeling in propensity score estimation: an evaluation of logistic regression, bCART, and the covariate-balancing
    propensity score. *American Journal of Epidemiology*, 180(6), 645-655.
    """
    # Preparation of input shapes and object types
    X, y, beta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=None)

    # Determining transformation function to use for the regression model
    transform = _model_transform_(model='logistic')    # Looking up corresponding transformation
    pred_y = transform(np.dot(X, beta) + offset)       # Generating predicted values via speedy matrix calculation

    # Allowing for a weighted linear model
    w = generate_weights(weights=weights, n_obs=X.shape[0])

    # Return weighted regression balancing moments for the CBPS
    if balance_to is None:
        return w*((y/pred_y - (1-y)/(1-pred_y)) * X).T
    elif balance_to == 1:
        return w*((y - (1-y)*pred_y/(1-pred_y)) * X).T
    elif balance_to == 0:
        return w*((y*(1-pred_y)/pred_y - (1-y)) * X).T
    else:
        raise ValueError("The `balance_to` condition must be specified as `None` (balance to the overall population),"
                         "`1` (balance to y=1), or `0` (balance to y=0). Instead, "+str(balance_to)+" was provided.")


def ee_functional_regression(theta, B, Y, model, X=None, weights=None):
    r"""Estimating equation for Function-on-Scalar Regression (FoSR). Model options include: linear, logistic, and
    Poisson FoSR. For :math:`t \in \mathcal{T}`, the FoSR model can be expressed as

    .. math::

        Y_i(t) = g \left( \beta_0 (t) + \beta_x (t) X_i \right)

    where :math:`Y` is the outcome variable at the index :math:`t`, :math:`g` is the transformation function for the
    given model (e.g., :math:`exp` for the Poisson model), :math:`X` is a scalar variable, and the coefficients of the
    model, :math:`\beta (t)` are *functions* as opposed to *scalars* (as in usual regression models).

    To fit the FoSR model, we assume that we have the outcome variable measured on a discrete grid of values. One can
    then fit a pooled regression model to estimate the coefficients of the FoSR model. To control or constrain how
    :math:`\beta` can vary by :math:`t`, a basis matrix (i.e., ``B``) is specified. The FoSR estimating equation is

    .. math::

        \sum_{i=1}^n
        \begin{bmatrix}
            \sum_{t} \left\{ Y_i(t) - g \left( \beta_0 (t) + \beta_x (t) X_i \right) \right\} B_i \\
            \sum_{t} \left\{ Y_i(t) - g \left( \beta_0 (t) + \beta_x (t) X_i \right) \right\} B_i X_i
        \end{bmatrix}
         = 0

    where :math:`B_i` is the basis matrix. Here, :math:`\beta_0` is a 1-by-`b` array, where :math:`b` is the number of
    columns in :math:`B_i`, and :math:`\beta_x` is similarly a 1-by-`b` array. The code is general to allow for an
    arbitrary number of elements in ``B`` and ``X``.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b \times (1+p)` values. Therefore, initial values should consist of the same number
        as the number of columns present in the basis matrix times the number of columns in the scalar matrix plus one.
        This can easily be implemented by ``[0, ] * B.shape[1] * (1 + X.shape[1])``.
    B : ndarray, list, vector
        2-dimensional vector of `n` observed values for the basis matrix. The basis matrix can be indicator terms for
        each time, splines, wavelets, polynomials, or other functional forms.
    Y : ndarray, list, vector
        2-dimensional vector of `n` observed outcomes to fit the model with.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    X : ndarray, list, vector, None, optional
        An optional 2-dimensional vector of `n` observed values for `p` variables. This argument is used to include
        scalar covariates as independent variables in the regression model. Default is ``None``, which only includes
        the basis matrix.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.

    Returns
    -------
    array :
        Returns a :math:`b\times(1+p)`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of an estimating equation(s) with ``ee_functional_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_functional_regression

    Some generic data to estimate the regression models


    References
    ----------
    Bauer A, Scheipl F, Küchenhoff H, & Gabriel AA. (2018). An introduction to semiparametric function-on-scalar
    regression. *Statistical Modelling*, 18(3-4), 346-364.

    Morris JS. (2015). Functional regression. *Annual Review of Statistics and Its Application*, 2(1), 321-359.
    """
    y_matrix = prep_matrix(Y, name='y')         # Y matrix representation for the function
    basis = prep_matrix(B, name='B')            # Basis for how coefficients are allowed to vary over time
    theta = prep_vector(theta, name='theta')    # Convert theta to a NumPy array
    n = y_matrix.shape[0]                       # Number of observations
    q = basis.shape[1]                          # Size of the basis matrix
    theta_b = theta[:q]                         # Coefficients for the basis matrix

    # Predicted values of Y given the basis matrix
    predictions = theta_b @ basis.T

    # Predictions shifted by coefficients constrained by the basis matrix
    if X is not None:
        X = prep_matrix(X, name='X', n_obs=n)
        p = X.shape[1]
        gamma = theta[q:].reshape(p, q)
        predictions = predictions + X @ gamma @ basis.T

    # Handling the weights argument
    w = generate_weights(weights=weights, n_obs=n)

    # Computing the residuals for the Y matrix
    transform = _model_transform_(model=model)   # Looking up corresponding transformation
    yt_hat = transform(predictions)              # Transforming predictions to right model scale
    residual = (y_matrix - yt_hat) * w[:, None]  # Computing the matrix of residuals

    # Processing the scores for the regression model
    rbasis = residual @ basis
    if X is None:
        ef_vals = rbasis
    else:
        score_X = (X[:, :, None] * rbasis[:, None, :]).reshape(n, -1)
        ef_vals = np.concatenate([rbasis, score_X], axis=1)

    # Returning the stacked estimating functions
    return ef_vals.T



#################################################################
# Robust Regression Estimating Equations


def ee_robust_regression(theta, X, y, model, k, loss='huber', weights=None, upper=None, lower=None, offset=None):
    r"""Estimating equations for (unscaled) robust regression. Robust linear regression is robust to outlying
    observations of the outcome variable. Currently, only linear regression is supported. The estimating equation is

    .. math::

        \sum_{i=1}^n f_k(Y_i - X_i^T \theta) X_i = 0

    where :math:`f_k(x)` is the corresponding robust loss function. Options for the loss function include: Huber,
    Tukey's biweight, Andrew's Sine, and Hampel. See ``robust_loss_function`` for further details on the loss
    functions for the robust mean.

    Note
    ----
    The estimating-equation is not non-differentiable everywhere for some loss functions. Therefore, it is assumed that
    no points occur exactly at the non-differentiable points. For truly continuous :math:`Y`, the probability of that
    occurring is zero.


    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented via ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options include: ``'linear'`` (linear regression).
    k : int, float
        Tuning or hyperparameter for the chosen loss function. Notice that the choice of hyperparameter should depend
        on the chosen loss function.
    loss : str, optional
        Robust loss function to use. Default is ``'huber'``. See the ``robust_loss_functions`` documentation for the
        complete list of options.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    lower : int, float, None, optional
        Lower parameter for the Hampel loss function. This parameter does not impact the other loss functions.
        Default is ``None``.
    upper : int, float, None, optional
        Upper parameter for the Hampel loss function. This parameter does not impact the other loss functions.
        Default is ``None``.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_robust_regression`` should be done similar to the
    following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_robust_regression

    Some generic data to estimate a robust linear regression model

    >>> n = 100
    >>> data = pd.DataFrame()
    >>> data['X'] = np.random.normal(size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y'] = 0.5 + 2*data['X'] - 1*data['Z'] + np.random.normal(loc=0, scale=3, size=n)
    >>> data['C'] = 1

    >>> X = data[['C', 'X', 'Z']]
    >>> y = data['Y']

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations for Huber's robust regression

    >>> def psi(theta):
    >>>         return ee_robust_regression(theta=theta, X=X, y=y, model='linear', k=1.345, loss='huber')

    Calling the M-estimator procedure (note that ``init`` has 3 values now, since ``X.shape[1]`` is 3).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0.,])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Andrews DF. (1974). A robust method for multiple linear regression. *Technometrics*, 16(4), 523-531.

    Beaton AE & Tukey JW (1974). The fitting of power series, meaning polynomials, illustrated on band-spectroscopic
    data. *Technometrics*, 16(2), 147-185.

    Boos DD, & Stefanski LA. (2013). M-estimation (estimating equations). In Essential Statistical Inference
    (pp. 297-337). Springer, New York, NY.

    Hampel FR. (1971). A general qualitative definition of robustness. *The Annals of Mathematical Statistics*,
    42(6), 1887-1896.

    Huber PJ. (1964). Robust Estimation of a Location Parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101.

    Huber PJ, Ronchetti EM. (2009) Robust Statistics 2nd Edition. Wiley. pgs 98-100
    """
    # Preparation of input shapes and object types
    X, y, beta, offset = _prep_inputs_(X=X, y=y, theta=theta, penalty=None, offset=offset)

    # Allowing for a weighted linear model
    w = generate_weights(weights=weights, n_obs=X.shape[0])

    # Determining transformation function to use for the regression model
    transform = _model_transform_(model=model,                # Looking up corresponding transformation
                                  assert_linear_model=True)   # ... and make sure it is a linear model
    pred_y = transform(np.dot(X, beta) + offset)              # Generating predicted values

    # Generating predictions and applying Huber function for robust
    residual = robust_loss_functions(residual=y - pred_y,     # Calculating robust residuals
                                     k=k,                     # ... hyperparameter for loss function
                                     loss=loss,               # ... chosen loss function
                                     a=lower,                 # ... upper limit (Hampel only)
                                     b=upper)                 # ... lower limit (Hampel only)

    # Output b-by-n matrix
    return w*(residual * X).T    # Score function


#################################################################
# Penalized Regression Estimating Equations


def ee_ridge_regression(theta, X, y, model, penalty, weights=None, center=0., offset=None):
    r"""Estimating equations for ridge regression. Ridge regression applies an L2-regularization through a squared
    magnitude penalty. The estimating equation for Ridge linear regression is

    .. math::

        \sum_{i=1}^n \left\{(Y_i - X_i^T \theta) X_i - \lambda \theta \right\} = 0

    where :math:`\lambda` is the penalty term.

    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Note
    ----
    The 'strength' of the penalty term is indicated by :math:`\lambda`, which is the ``penalty`` argument scaled (or
    divided by) the number of observations.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented via ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consists of a single value or `b` values (to match the length of ``theta``). The penalty is scaled by `n`.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    center : int, float, ndarray, list, vector, optional
        Center or reference value to penalized estimated coefficients towards. Default is ``0``, which penalized
        coefficients towards the null. Other center values can be specified for all coefficients (by providing an
        integer or float) or covariate-specific centering values (by providing a vector of values of the same length as
        X).
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_ridge_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_ridge_regression

    Some generic data to estimate Ridge regression models

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['V'] = np.random.normal(size=n)
    >>> data['W'] = np.random.normal(size=n)
    >>> data['X'] = data['W'] + np.random.normal(scale=0.25, size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y1'] = 0.5 + 2*data['W'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(1 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations. Note that the penalty is a list of values. Here, we are *not*
    penalizing the intercept (which is generally recommended when the intercept is unlikely to be zero). The remainder
    of covariates have a penalty of 10 applied.

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y1']
    >>>     return ee_ridge_regression(theta=theta, X=x, y=y, model='linear', penalty=penalty_vals)

    Calling the M-estimator (note that ``init`` has 5 values now, since ``X.shape[1]`` is 5).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0., 0.])
    >>> estr.estimate(solver='lm')

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Next, we can estimate the parameters for a logistic regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y2']
    >>>     return ee_ridge_regression(theta=theta, X=x, y=y, model='logistic', penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0., 0.])
    >>> estr.estimate(solver='lm')

    Finally, we can estimate the parameters for a Poisson regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y3']
    >>>     return ee_ridge_regression(theta=theta, X=x, y=y, model='poisson', penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0., 0.])
    >>> estr.estimate(solver='lm')

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Fu WJ. (1998). Penalized regressions: the Bridge versus the LASSO. *Journal of Computational and Graphical
    Statistics*, 7(3), 397-416.

    Fu WJ. (2003). Penalized estimating equations. *Biometrics*, 59(1), 126-132.
    """
    # Calling internal bridge penalized regression for implementation
    return ee_bridge_regression(theta=theta,
                                X=X, y=y,
                                model=model,
                                weights=weights,
                                penalty=penalty, gamma=2, center=center,
                                offset=offset)


def ee_lasso_regression(theta, X, y, model, penalty, epsilon=3.e-3, weights=None, center=0., offset=None):
    r"""Estimating equation for an approximate LASSO (least absolute shrinkage and selection operator) regressor. LASSO
    regression applies an L1-regularization through a magnitude penalty.

    The estimating equation for the approximate LASSO linear regression is

    .. math::

        \sum_{i=1}^n \left\{(Y_i - X_i^T \theta) X_i - \lambda (1 + \epsilon) | \theta |^{\epsilon} sign(\theta)
        \right\} = 0

    where :math:`\lambda` is the penalty term.

    Note
    ----
    As the derivative of the estimating equation for LASSO is not defined at :math:`\theta=0`, the bread (and sandwich)
    cannot be used to estimate the variance in all settings.


    Here, an approximation based on the bridge penalty for the LASSO is used. For the bridge penalty, LASSO is the
    special case where :math:`\epsilon = 0`. By making :math:`\epsilon > 0`, we can approximate the LASSO. The true
    LASSO may not be possible to implement due to the existence of multiple solutions

    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Note
    ----
    The 'strength' of the penalty term is indicated by :math:`\lambda`, which is the ``penalty`` argument scaled (or
    divided by) the number of observations.


    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented via ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consists of a single value or `b` values (to match the length of ``theta``).  The penalty is scaled by `n`.
    epsilon : float, optional
        Approximation error to use for the LASSO approximation. Default argument is ``0.003``, which results in a
        bridge penalty of ``1.0003``.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    center : int, float, ndarray, list, vector, optional
        Center or reference value to penalized estimated coefficients towards. Default is ``0``, which penalized
        coefficients towards the null. Other center values can be specified for all coefficients (by providing an
        integer or float) or covariate-specific centering values (by providing a vector of values of the same length as
        X).
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_lasso_regression`` should be done similar to the
    following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_lasso_regression

    Some generic data to estimate a LASSO regression model

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['V'] = np.random.normal(size=n)
    >>> data['W'] = np.random.normal(size=n)
    >>> data['X'] = data['W'] + np.random.normal(scale=0.25, size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y1'] = 0.5 + 2*data['W'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(1 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations. Note that the penalty is a list of values. Here, we are *not*
    penalizing the intercept (which is generally recommended when the intercept is unlikely to be zero). The remainder
    of covariates have a penalty of 10 applied.

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y1']
    >>>     return ee_lasso_regression(theta=theta, X=x, y=y, model='linear', penalty=penalty_vals)

    Calling the M-estimator (note that ``init`` has 5 values now, since ``X.shape[1]`` is 5).

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Inspecting the parameter estimates

    >>> estr.theta

    Next, we can estimate the parameters for a logistic regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y2']
    >>>     return ee_lasso_regression(theta=theta, X=x, y=y, model='logistic', penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Finally, we can estimate the parameters for a Poisson regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y3']
    >>>     return ee_lasso_regression(theta=theta, X=x, y=y, model='poisson', penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Fu WJ. (1998). Penalized regressions: the Bridge versus the LASSO. *Journal of Computational and Graphical
    Statistics*, 7(3), 397-416.

    Fu WJ. (2003). Penalized estimating equations. *Biometrics*, 59(1), 126-132.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be greater than zero for the approximate LASSO")

    # Calling internal bridge penalized regression for implementation
    return ee_bridge_regression(theta=theta,
                                X=X, y=y,
                                model=model,
                                weights=weights,
                                penalty=penalty, gamma=1+epsilon, center=center,
                                offset=offset)


def ee_dlasso_regression(theta, X, y, model, penalty, s=1e-6, weights=None, center=0., offset=None):
    r"""Estimating equation for a differentiable LASSO (least absolute shrinkage and selection operator) regressor.
    LASSO regression applies an L1-regularization through a magnitude penalty.

    The estimating equation for the differentiable LASSO linear regression is

    .. math::

        \sum_{i=1}^n \left\{(Y_i - X_i^T \theta) X_i -
        \lambda \left[ 2 \Phi(\theta / s) + 2 (\theta / s) \phi(\theta / s) - 1 \right]
        \right\} = 0

    where :math:`\lambda` is the penalty term, and :math:`\Phi,\phi` are the CDF and PDF for the standard normal.

    Here, the penalty function is a modification of the standard LASSO penalty. As the scaling factor :math:`s` goes to
    zero, the behavior of dLASSO goes towards the behavior of LASSO. Importantly, dLASSO is differentiable, unlike the
    standard LASSO.

    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Note
    ----
    The 'strength' of the penalty term is indicated by :math:`\lambda`, which is the ``penalty`` argument scaled (or
    divided by) the number of observations.


    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented via ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consists of a single value or `b` values (to match the length of ``theta``).  The penalty is scaled by `n`.
    s : float, optional
        Slope of the penalty for the dLASSO. Default argument is ``1e-6``.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    center : int, float, ndarray, list, vector, optional
        Center or reference value to penalized estimated coefficients towards. Default is ``0``, which penalized
        coefficients towards the null. Other center values can be specified for all coefficients (by providing an
        integer or float) or covariate-specific centering values (by providing a vector of values of the same length as
        X).
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_dlasso_regression`` should be done similar to the
    following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_dlasso_regression

    Some generic data to estimate a dLASSO regression model

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['V'] = np.random.normal(size=n)
    >>> data['W'] = np.random.normal(size=n)
    >>> data['X'] = data['W'] + np.random.normal(scale=0.25, size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y1'] = 0.5 + 2*data['W'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(1 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations. Note that the penalty is a list of values. Here, we are *not*
    penalizing the intercept (which is generally recommended when the intercept is unlikely to be zero). The remainder
    of covariates have a penalty of 10 applied.

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y1']
    >>>     return ee_dlasso_regression(theta=theta, X=x, y=y, model='linear', penalty=penalty_vals)

    Calling the M-estimator (note that ``init`` has 5 values now, since ``X.shape[1]`` is 5).

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Inspecting the parameter estimates

    >>> estr.theta

    Next, we can estimate the parameters for a logistic regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y2']
    >>>     return ee_dlasso_regression(theta=theta, X=x, y=y, model='logistic', penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Finally, we can estimate the parameters for a Poisson regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y3']
    >>>     return ee_dlasso_regression(theta=theta, X=x, y=y, model='poisson', penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Haselimashhadi H. (2019). A unified class of penalties with the capability of producing a differentiable
    alternative to l1 norm penalty. *Communications in Statistics - Theory and Methods*, 48(22), 5530-5545.
    """
    # Preparation of input shapes and object types
    X, y, beta, penalty, center, offset = _prep_inputs_(X=X, y=y, theta=theta,
                                                        penalty=penalty, center=center,
                                                        offset=offset)

    # Determining transformation function to use for the regression model
    transform = _model_transform_(model=model)    # Looking up corresponding transformation
    pred_y = transform(np.dot(X, beta) + offset)  # Generating predicted values

    # Allowing for a weighted penalized regression model
    w = generate_weights(weights=weights, n_obs=X.shape[0])

    # Creating penalty term for dLASSO regression
    penalty_terms = _dlasso_penalty_(theta=theta, penalty=penalty, s=s, n_obs=y.shape[0], center=center)

    # Output b-by-n matrix
    return w * (((y - pred_y) * X).T - penalty_terms[:, None])  # Score function with penalty term subtracted off


def ee_elasticnet_regression(theta, X, y, model, penalty, ratio, epsilon=3.e-3, weights=None, center=0., offset=None):
    r"""Estimating equations for Elastic-Net regression. Elastic-Net applies both L1- and L2-regularization at a
    pre-specified ratio. Notice that the L1 penalty is based on an approximation. See ``ee_lasso_regression`` for
    further details on the approximation for the L1 penalty.

    The estimating equation for Elastic-Net linear regression with the approximate L1 penalty is

    .. math::

        \sum_{i=1}^n \left\{ (Y_i - X_i^T \theta) X_i - \lambda r (1 + \epsilon)
        | \theta |^{\epsilon} sign(\theta) - \lambda (1-r) \theta \right\} = 0

    where :math:`\lambda` is the penalty term and :math:`r` is the ratio for the L1 vs L2 penalty.

    Note
    ----
    As the derivative of the estimating equation for LASSO is not defined at :math:`\theta=0`, the bread (and sandwich)
    cannot be used to estimate the variance in all settings.


    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Note
    ----
    The 'strength' of the penalty term is indicated by :math:`\lambda`, which is the ``penalty`` argument scaled (or
    divided by) the number of observations.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented via ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consists of a single value or `b` values (to match the length of ``theta``). The penalty is scaled by `n`.
    ratio : float
        Ratio for the L1 vs L2 penalty in Elastic-net. The ratio must be be :math:`0 \le r \le 1`. Setting ``ratio=1``
        results in LASSO and ``ratio=0`` results in ridge regression.
    epsilon : float, optional
        Approximation error to use for the LASSO approximation. Default argument is ``0.003``, which results in a
        bridge penalty of ``1.0003``.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of n weights. Default is ```None``, which assigns a weight of 1 to all observations.
    center : int, float, ndarray, list, vector, optional
        Center or reference value to penalized estimated coefficients towards. Default is ``0``, which penalized
        coefficients towards the null. Other center values can be specified for all coefficients (by providing an
        integer or float) or covariate-specific centering values (by providing a vector of values of the same length as
        X).
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_elasticnet_regression`` should be done similar to the
    following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_elasticnet_regression

    Some generic data to estimate a Elastic-Net regression model

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['V'] = np.random.normal(size=n)
    >>> data['W'] = np.random.normal(size=n)
    >>> data['X'] = data['W'] + np.random.normal(scale=0.25, size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y1'] = 0.5 + 2*data['W'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(1 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations. Note that the penalty is a list of values. Here, we are *not*
    penalizing the intercept (which is generally recommended when the intercept is unlikely to be zero). The remainder
    of covariates have a penalty of 10 applied.

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y1']
    >>>     return ee_elasticnet_regression(theta=theta, X=x, y=y, model='linear', ratio=0.5, penalty=penalty_vals)

    Calling the M-estimator (note that ``init`` has 5 values now, since ``X.shape[1]`` is 5).

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate()

    Inspecting the parameter estimates

    >>> estr.theta

    Next, we can estimate the parameters for a logistic regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y2']
    >>>     return ee_elasticnet_regression(theta=theta, X=x, y=y, model='logistic', ratio=0.5, penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Finally, we can estimate the parameters for a Poisson regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y3']
    >>>     return ee_elasticnet_regression(theta=theta, X=x, y=y, model='poisson', ratio=0.5, penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=20000)

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Fu WJ. (1998). Penalized regressions: the Bridge versus the LASSO. *Journal of Computational and Graphical
    Statistics*, 7(3), 397-416.

    Fu WJ. (2003). Penalized estimating equations. *Biometrics*, 59(1), 126-132.
    """
    # Preparation of input shapes and object types
    X, y, beta, penalty, center, offset = _prep_inputs_(X=X, y=y, theta=theta,
                                                        penalty=penalty, center=center,
                                                        offset=offset)

    # Determining transformation function to use for the regression model
    transform = _model_transform_(model=model)    # Looking up corresponding transformation
    pred_y = transform(np.dot(X, beta) + offset)  # Generating predicted values

    # Allowing for a weighted penalized regression model
    w = generate_weights(weights=weights, n_obs=X.shape[0])

    # Creating penalty term for ridge regression (bridge with gamma=2 is the special case of ridge)
    if epsilon < 0:
        raise ValueError("epsilon must be greater than zero for the approximate LASSO")
    if not 0 <= ratio <= 1:
        raise ValueError("The elastic-net penalty is only defined for 0 <= ratio <= 1. The input L1:L2 ratio was "
                         + str(ratio))
    penalty_l1 = _bridge_penalty_(theta=theta, n_obs=X.shape[0], penalty=penalty, gamma=1+epsilon, center=center)
    penalty_l2 = _bridge_penalty_(theta=theta, n_obs=X.shape[0], penalty=penalty, gamma=2, center=center)
    penalty_terms = ratio*penalty_l1 + (1-ratio)*penalty_l2

    # Output b-by-n matrix
    return w * (((y - pred_y) * X).T - penalty_terms[:, None])  # Score function with penalty term subtracted off


def ee_bridge_regression(theta, X, y, model, penalty, gamma, weights=None, center=0., offset=None):
    r"""Estimating equation for bridge penalized regression. The bridge penalty is a generalization of penalized
    regression, that includes L1 and L2-regularization as special cases.

    Note
    ----
    While the bridge penalty is defined for :math:`\gamma > 0`, the provided estimating equation only supports
    :math:`\gamma \ge 1`. Additionally, the derivative of the estimating equation is not defined when
    :math:`\gamma<2`. Therefore, the bread (and sandwich) cannot be used to estimate the variance in those settings.


    The estimating equation for bridge penalized linear regression is

    .. math::

        \sum_{i=1}^n \left\{ (Y_i - X_i^T \theta) X_i - \lambda \gamma | \theta |^{\gamma - 1} sign(\theta) \right\} = 0

    where :math:`\lambda` is the penalty term and :math:`\gamma` is a tuning parameter.

    Here, :math:`\theta` is a 1-by-`b` array, which corresponds to the coefficients in the corresponding regression
    model and `b` is the distinct covariates included as part of ``X``. For example, if ``X`` is a 3-by-`n` matrix, then
    :math:`\theta` will be a 1-by-3 array. The code is general to allow for an arbitrary number of elements in ``X``.

    Note
    ----
    The 'strength' of the penalty term is indicated by :math:`\lambda`, which is the ``penalty`` argument scaled (or
    divided by) the number of observations.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b` values. Therefore, initial values should consist of the same number as the
        number of columns present. This can easily be implemented via ``[0, ] * X.shape[1]``.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consists of a single value or `b` values (to match the length of ``theta``). The penalty is scaled by `n`.
    gamma : float
        Hyperparameter for the bridge penalty, defined for :math:`\gamma > 0`. However, only :math:`\gamma \ge 1` are
        supported.
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of n weights. Default is ``None``, which assigns a weight of 1 to all observations.
    center : int, float, ndarray, list, vector, optional
        Center or reference value to penalized estimated coefficients towards. Default is ``0``, which penalized
        coefficients towards the null. Other center values can be specified for all coefficients (by providing an
        integer or float) or covariate-specific centering values (by providing a vector of values of the same length as
        X).
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a `b`-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_bridge_regression`` should be done similar to the
    following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_bridge_regression

    Some generic data to estimate a bridge regression model

    >>> n = 500
    >>> data = pd.DataFrame()
    >>> data['V'] = np.random.normal(size=n)
    >>> data['W'] = np.random.normal(size=n)
    >>> data['X'] = data['W'] + np.random.normal(scale=0.25, size=n)
    >>> data['Z'] = np.random.normal(size=n)
    >>> data['Y1'] = 0.5 + 2*data['W'] - 1*data['Z'] + np.random.normal(loc=0, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(0.5 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(1 + 2*data['W'] - 1*data['Z']), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression.

    Defining psi, or the stacked estimating equations. Note that the penalty is a list of values. Here, we are *not*
    penalizing the intercept (which is generally recommended when the intercept is unlikely to be zero). The remainder
    of covariates have a penalty of 10 applied.

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y']
    >>>     return ee_bridge_regression(theta=theta, X=x, y=y, model='linear', gamma=2.3, penalty=penalty_vals)

    Calling the M-estimator (note that ``init`` has 5 values now, since ``X.shape[1]`` is 5).

    >>> estr = MEstimator(stacked_equations=psi, init=[0., 0., 0., 0., 0.])
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    Next, we can estimate the parameters for a logistic regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y2']
    >>>     return ee_bridge_regression(theta=theta, X=x, y=y, model='logistic', gamma=2.3, penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=5000)

    Finally, we can estimate the parameters for a Poisson regression model as follows

    >>> penalty_vals = [0., 10., 10., 10., 10.]
    >>> def psi(theta):
    >>>     x, y = data[['C', 'V', 'W', 'X', 'Z']], data['Y3']
    >>>     return ee_bridge_regression(theta=theta, X=x, y=y, model='poisson', gamma=2.3, penalty=penalty_vals)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.01, 0.01, 0.01, 0.01, 0.01])
    >>> estr.estimate(solver='lm', maxiter=5000)

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Fu WJ. (1998). Penalized regressions: the Bridge versus the LASSO. *Journal of Computational and Graphical
    Statistics*, 7(3), 397-416.

    Fu WJ. (2003). Penalized estimating equations. *Biometrics*, 59(1), 126-132.
    """
    # Preparation of input shapes and object types
    X, y, beta, penalty, center, offset = _prep_inputs_(X=X, y=y, theta=theta,
                                                        penalty=penalty, center=center,
                                                        offset=offset)

    # Determining transformation function to use for the regression model
    transform = _model_transform_(model=model)    # Looking up corresponding transformation
    pred_y = transform(np.dot(X, beta) + offset)  # Generating predicted values

    # Allowing for a weighted penalized regression model
    w = generate_weights(weights=weights, n_obs=X.shape[0])

    # Creating penalty term for ridge regression (bridge with gamma=2 is the special case of ridge)
    penalty_terms = _bridge_penalty_(theta=theta, n_obs=X.shape[0], penalty=penalty, gamma=gamma, center=center)

    # Output b-by-n matrix
    return w * (((y - pred_y) * X).T - penalty_terms[:, None])  # Score function with penalty term subtracted off


#################################################################
# Flexible Regression Estimating Equations


def ee_additive_regression(theta, X, y, specifications, model, weights=None, offset=None):
    r"""Estimating equation for Generalized Additive Models (GAMs). GAMs are an extension of generalized linear models
    that allow for more flexible specifications of relationships of continuous variables. This flexibility is
    accomplished via splines. To further control the flexibility, the spline terms are penalized.

    Note
    ----
    The implemented GAM uses L2-penalization. This penalization only applies to the generated spline terms
    (i.e., penalization decreases the 'wiggliness' of the estimated relationships).


    The estimating equation for a generalized additive linear regression model is

    .. math::

        \sum_{i=1}^n \left\{ (Y_i - f(X_i)^T \theta) f(X_i) - \lambda \theta \right\} = 0

    where :math:`\lambda` is the penalty term.

    While this looks similar to Ridge regression, there are two important differences: the function :math:`f()` and
    how :math:`\lambda` is defined. First, the function :math:`f()` denotes a general vector function. For spline terms,
    this function defines the basis functions for the splines (set via the ``specifications`` parameter). For non-spline
    terms, this is the identity function (i.e., no changes are made to the input). This setup allows for terms
    to be selectively modeled using splines (e.g., categorical features are not modeled using splines). Next, the
    penalty term, :math:`\lambda`, is only non-zero for :math:`\theta` that correspond to parameters for splines (i.e.,
    only the spline terms are penalized). This is distinction from default Ridge regression, which penalizes all terms
    in the model.

    Note
    ----
    Originally, GAMs were implemented via splines with a knot at each unique values of :math:`X`. More recently, GAMs
    use a more moderate amount of knots to improve computationally efficiency. Both versions can be implemented by
    ``ee_additive_regression`` through setting the knot locations.


    Here, :math:`\theta` is a 1-by-(`b`+`k`) array, where `b` is the distinct covariates included as part of ``X`` and
    the `k` distinct spline basis functions. For example, if ``X`` is a 2-by-`n` matrix with a 10-knot natural spline
    for the second column in X, then :math:`\theta` will be a 1-by-(2+9) array. The code is general to allow for an
    arbitrary number of X variables and spline knots.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta in this case consists of `b`+`k` values. Number of values should match the number of columns in the
        additive design matrix.
    X : ndarray, list, vector
        2-dimensional vector of `n` observed values for `b` variables.
    y : ndarray, list, vector
        1-dimensional vector of `n` observed values.
    specifications : list, dict, None
        A list of dictionaries that define the hyperparameters for the spline (e.g., number of knots, strength of
        penalty). For terms that should not have splines, ``None`` should be specified instead (see examples below).
        Each dictionary supports the following parameters: "knots", "natural", "power", "penalty"
        knots (list): controls the position of the knots, with knots are placed at given locations. There is no
        default, so must be specified by the user.
        natural (bool): controls whether to generate natural (restricted) or unrestricted splines.
        Default is ``True``, which corresponds to natural splines.
        power (float): controls the power to raise the spline terms to. Default is 3, which corresponds to cubic
        splines.
        penalty (float): penalty term (:math:`\lambda`) applied to each corresponding spline basis term. Default is 0,
        which applies no penalty to the spline basis terms.
    model : str
        Type of regression model to estimate. Options are ``'linear'`` (linear regression), ``'logistic'`` (logistic
        regression), and ``'poisson'`` (Poisson regression).
    weights : ndarray, list, vector, None, optional
        1-dimensional vector of `n` weights. Default is ``None``, which assigns a weight of 1 to all observations.
    offset : ndarray, list, vector, None, optional
        A 1-dimensional offset to be included in the model. Default is ``None``, which applies no offset term.

    Returns
    -------
    array :
        Returns a (`b`+`k`)-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of a estimating equation(s) with ``ee_additive_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from scipy.stats import logistic
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_additive_regression
    >>> from delicatessen.utilities import additive_design_matrix, regression_predictions

    Some generic data to estimate a generalized additive model

    >>> n = 2000
    >>> data = pd.DataFrame()
    >>> x = np.random.uniform(-5, 5, size=n)
    >>> data['X'] = x
    >>> data['Y1'] = np.exp(x+0.5)) + np.abs(x) + np.random.normal(scale=1.5, size=n)
    >>> data['Y2'] = np.random.binomial(n=1, p=logistic.cdf(np.exp(np.sin(x+0.5)) + np.abs(x)), size=n)
    >>> data['Y3'] = np.random.poisson(lam=np.exp(np.exp(np.sin(x+0.5)) + np.abs(x)), size=n)
    >>> data['C'] = 1

    Note that ``C`` here is set to all 1's. This will be the intercept in the regression. Further, notice that the
    relationship between ``X`` and the various ``Y``'s is not linear.

    The design matrix for linear regression would be ``X = np.asarray(d[['C', 'X']])``. As the intercept is a constant,
    we only want spline terms to be applied to ``'X'`` column. To define the spline specifications, we create the
    following list

    >>> specs = [None, {"knots": [-4, -3, -2, -1, 0, 1, 2, 3, 4], "penalty": 10}]

    This tells ``ee_additive_regression`` to not generate a spline term for the first column in the input design matrix
    and to generate a default spline with knots at the specified locations and penalty of 10 for the second column in
    the input design matrix. Interally, the design matrix processing is done by the ``additive_design_matrix`` utility
    function. We can see what the output of that function looks like via

    >>> Xa_design = additive_design_matrix(X=np.asarray(data[['C', 'X']]), specifications=specs)

    That output matrix is the corresponding design matrix. Use of the ``additive_design_matrix`` utility will be
    demonstrated later for generating predictions from the estimated parameters.

    Now psi, or the stacked estimating equations.

    >>> def psi(theta):
    >>>     x, y = data[['C', 'X']], data['Y']
    >>>     return ee_additive_regression(theta=theta, X=x, y=y, model='linear', specifications=specs)

    Calling the M-estimator. Note that the input initial values depends on the number of splines being generated. To
    easily determine the number of initial values, we can use the shape of the previously generated design matrix
    (``Xa_design``)

    >>> n_params = Xa_design.shape[1]
    >>> estr = MEstimator(stacked_equations=psi, init=[0., ]*n_params)
    >>> estr.estimate()

    Inspecting the parameter estimates, variance, and confidence intervals

    >>> estr.theta
    >>> estr.variance
    >>> estr.confidence_intervals()

    While all these estimates can be easily inspected, interpretting them is not easy. Instead, we can generate
    predictions from the GAM and plot the estimated regression line. To do this, we will first create a new design
    matrix where ``'X'`` is evenly spaced over a range of values

    >>> p = pd.DataFrame()
    >>> p['X'] = np.linspace(-5, 5, 200)
    >>> p['C'] = 1
    >>> Xa_pred = additive_design_matrix(X=np.asarray(p[['C', 'X']]), specifications=specs)

    To generate the predicted values of Y (and the corresponding confidence intervals), we do the following

    >>> yhat = regression_predictions(Xa_pred, theta=estr.theta, covariance=estr.variance)

    For further details, see the ``regression_predictions`` utility function documentation.

    Other optional specifications are available for the spline terms. Here, we will specify an unrestricted quadratic
    spline with a penalty of 5.5 for the second column of the design matrix.

    >>> specs = [None, {"knots": [-4, -2, 0, 2, 4], "natural": False, "power": 2, "penalty": 5.5}]

    See the documentation of ``additive_design_matrix`` for additional examples of how to specify the additive design
    matrix and corresponding splines.

    Lastly, knots could be placed at each unique observation via

    >>> specs = [None, {"knots": np.unique(data['X']), "penalty": 500}]

    Note that the penalty is increased here (as the number of knots has dramatically increased).

    A GAM for a binary outcome (i.e., logistic regression) can be implemented as follows

    >>> specs = [None, {"knots": [-4, -3, -2, -1, 0, 1, 2, 3, 4], "penalty": 10}]
    >>> Xa_design = additive_design_matrix(X=np.asarray(data[['C', 'X']]), specifications=specs)
    >>> n_params = Xa_design.shape[1]

    >>> def psi(theta):
    >>>     x, y = data[['C', 'X']], data['Y2']
    >>>     return ee_additive_regression(theta=theta, X=x, y=y, model='logistic', specifications=specs)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.]*n_params)
    >>> estr.estimate(solver='lm', maxiter=5000)

    A GAM for count outcomes (i.e., Poisson regression) can be implemented as follows

    >>> specs = [None, {"knots": [-4, -3, -2, -1, 0, 1, 2, 3, 4], "penalty": 10}]
    >>> Xa_design = additive_design_matrix(X=np.asarray(data[['C', 'X']]), specifications=specs)
    >>> n_params = Xa_design.shape[1]

    >>> def psi(theta):
    >>>     x, y = data[['C', 'X']], data['Y3']
    >>>     return ee_additive_regression(theta=theta, X=x, y=y, model='poisson', specifications=specs)

    >>> estr = MEstimator(stacked_equations=psi, init=[0.]*n_params)
    >>> estr.estimate(solver='lm', maxiter=5000)

    Weighted models can be estimated by specifying the optional ``weights`` argument.

    References
    ----------
    Fu WJ. (2003). Penalized estimating equations. *Biometrics*, 59(1), 126-132.

    Hastie TJ. (2017). Generalized additive models. *In Statistical models in S* (pp. 249-307). Routledge.

    Marx BD, & Eilers PH. (1998). Direct generalized additive modeling with penalized likelihood.
    *Computational Statistics & Data Analysis*, 28(2), 193-209.

    Wild CJ, & Yee TW. (1996). Additive extensions to generalized estimating equation methods.
    *Journal of the Royal Statistical Society: Series B (Methodological)*, 58(4), 711-725.
    """
    # Compute the design matrix for the additive model
    Xa, penalty = additive_design_matrix(X=X,                               # Create the additive design matrix
                                         specifications=specifications,     # ... with the provided specifications
                                         return_penalty=True)               # ... and return corresponding penalties

    # Apply spline-penalized regression
    return ee_bridge_regression(theta=theta, y=y, X=Xa,                     # Call bridge reg with additive design
                                model=model, penalty=penalty,               # ... matrix and processed penalties
                                gamma=2, weights=weights,                   # ... and set gamma=2 (Ridge reg)
                                center=0.,                                  # ... with splines ALWAYS penalized to zero
                                offset=offset)                              # ... and provided offset


#################################################################
# Meta-Analysis Regression Methods


def ee_meta_regression(theta, point_est, var_est, X=None):
    r"""Estimating equation for random-effects meta-regression using the Paule-Mandel method. This estimating equation
    allows for one to regress multiple point estimates with the inverse-variance weighted average. Importantly, this
    estimating equation also incorporates heterogeneity between studies via a random effect. The corresponding
    estimating equations are

    .. math::

        \sum_{j=1}^n
        \begin{bmatrix}
            \frac{1}{V_j + \tau^2} \times (E_j - X_j \beta^T) \\
            \frac{(E_j - \mu)^2}{V_j + \tau^2} - \frac{k-1}{k}
        \end{bmatrix}
        = 0

    where :math:`\theta = (\beta, \tau^2)`, :math:`\beta` is the weighted meta-regressionmean cofficients,
    :math:`\tau^2` is the between-study heterogeneity term, :math:`E_j` is the point estimate from study :math:`j`,
    :math:`X_j` is the design matrix consisting of the study covariates, and :math:`V_j` is the variance estimate.

    Here, ``delicatessen`` solves for the log-transformed :math:`\tau^2` rather than :math:`\tau^2` directly. This is
    due to :math:`\tau^2 > 0` and the log constraint enforces this to be non-negative. Note that issues will arise
    if :math:`\tau^2 = 0`, but a random-effect model would not be appropriate in that setting.

    Note
    ----
    Due to some of the underlying computations (an inversion of a matrix), ``deriv_method='exact'`` cannot be used
    with meta-regression.

    Parameters
    ----------
    theta : ndarray, list, vector
        Theta consists of ``p+1`` values.
    point_est : ndarray, list, vector
        1-dimensional vector of `s` point estimates. Note that these should be on a linear scale (e.g., risk or mean
        differences, log risk ratios)
    var_est : ndarray, list, vector
        1-dimensional vector of `s` corresponding variance estimates. Note that these should be on the same scale as
        those provided in ``point_est``.
    X : ndarray, list, vector, None
        2-dimensional vector of ``p`` covariates and ``s`` corresponding observations. Default is ``None``, which uses
        an intercept-only meta-regression model.

    Returns
    -------
    array :
        Returns (`p`+1)-by-`n` NumPy array evaluated for the input ``theta``.

    Examples
    --------
    Construction of estimating equations with ``ee_meta_regression`` should be done similar to the following

    >>> import numpy as np
    >>> import pandas as pd
    >>> from delicatessen import MEstimator
    >>> from delicatessen.estimating_equations import ee_meta_regression

    Some generic data to estimate a random-effects meta-regression model with.

    >>> d = pd.DataFrame()
    >>> d['X'] = [0, 0, 1, 1, 0, 0, 1, 2, 1, 0, 0, 1, 0]
    >>> d['P'] = [-0.89, -1.58, -1.35, -1.44, -0.22, -0.78, -1.62, 0.02, -0.46, -1.37, -0.33, 0.44, -0.02]
    >>> d['V'] = [0.32, 0.19, 0.41, 0.02, 0.05, 0.01, 0.22, 0.01, 0.06, 0.07, 0.02, 0.53, 0.07]
    >>> d['I'] = 1

    Defining psi, or the stacked estimating equations

    >>> def psi(theta):
    >>>     return ee_meta_regression(theta, point_est=d['P'], var_est=d['V'], X=d[['I', 'X']])

    Calling the M-estimation procedure (``init`` requires 3 values, since there is 2 coefficients in the model).

    >>> estr = MEstimator(psi, init=[np.mean(d['P']), 0., 0.])
    >>> estr.estimate(solver='lm')

    When considering ratio measures, the meta-regression model should be fit using the log-transformed point estimates
    (and the variance estimate for the log-ratio). ``delicatessen`` does not implement these transformations.

    References
    ----------
    Paule RC & Mandel J. (1982). Consensus values and weighting factors.
    *Journal of research of the National Bureau of Standards*, 87(5), 377.
    """
    # Preparation of input shapes and object types
    beta = theta[:-1]                                        # Regression model parameters
    tau_sq = np.exp(theta[-1])                               # log-transformed random-effect
    est_v = np.asarray(var_est)                              # Converting to NumPy array
    n = est_v.shape[0]                                       # Number of observations

    # Preparing regression covariates for processing
    if X is None:  # Creating intercept-only design matrix if None is specified
        X = np.ones((n, 1))
    X, y, beta_, offset = _prep_inputs_(X=X, y=point_est, theta=beta,
                                        penalty=None, offset=None)

    # Predicted values from model
    phat = np.dot(X, beta)                                   # Model-predicted point estimates
    residual = y - phat[:, None]                             # Computing the residuals for the model

    # Constructing study-specific weights
    weight = 1 / (est_v + tau_sq)                            # Weight the incorporates between-study heterogeneity
    cov_matrix = np.linalg.inv(X.T @ (X * weight[:, None]))
    h_ii = weight * np.einsum('ij,jk,ik->i',
                              X, cov_matrix, X)

    # Computing estimating functions
    ee_beta = weight * (residual * X).T                      # Estimating function for the regression parameters
    ee_tau = (residual.T[0]**2 / (est_v+tau_sq)) - (1-h_ii)  # Estimating function for the log random effect

    # Returning stacked estimating functions
    return np.vstack([ee_beta, ee_tau])


#################################################################
# Utility functions for regression equations

def _prep_inputs_(X, y, theta, penalty=None, center=None, offset=None, y_shape='column'):
    """Internal use function to simplify variable transformations for regression. This function is used on the inputs
    to ensure they are the proper shapes

    Parameters
    ----------
    X : ndarray
        Dependent variables
    y : ndarray
        Independent variable
    theta : ndarray
        Input parameters
    penalty : ndarray, list, vector, None, optional
        Input penalty term(s)
    y_shape : str, optional
        Whether to reshape the y array. All regression functions, besides multinomial logit, beta, and functional
        regression, expect a reshaped array.

    Returns
    -------
    transformed parameters
    """
    if y_shape == 'column':                           # Most regression models expect column array
        y = prep_vector(y, name='y')[:, None]
    elif y_shape == 'vector':                         # Beta regression expects a vector for later calculations
        y = prep_vector(y, name='y')
    elif y_shape == 'matrix':                         # Multinomial-logit expects a matrix for Y
        y = prep_matrix(y, name='y')
    else:
        raise ValueError("The y_shape option " + str(y_shape) + " is not supported.")
    X = prep_matrix(X, name='X', n_obs=y.shape[0])    # Convert to NumPy array
    beta = prep_vector(theta, name='theta')[:, None]  # Convert to array and ensure correct shape for matrix algebra

    # Logic to determine the offset variable if requested
    if offset is None:                               # When offset is None
        offset = 0                                   # ... modify by adding a zero (i.e., no mod)
    else:                                            # Otherwise
        offset = prep_vector(offset, name='offset')  # ... pass forward a NumPy array
        offset = offset[:, None]                     # ... ensure shape is correct

    # What to return if penalty is or is not given
    if penalty is None:                              # Return the transformed objects
        return X, y, beta, offset
    else:                                            # Convert penalty term then return all
        penalty = np.asarray(penalty)                # Convert to NumPy array
        center = np.asarray(center)                  # Convert to NumPy array
        return X, y, beta, penalty, center, offset


def _model_transform_(model, assert_linear_model=False):
    """Internal use function to simplify the checking procedure for the model form to use. Takes the input string and
    returns the corresponding function for the variable transformation.

    Parameters
    ----------
    model : str
        Model identifier to calculate the transformation for
    assert_linear_model : bool, optional
        Flag to assert whether only a linear model is supported.

    Returns
    -------
    function
    """
    # Checking object type (and convert to lower-case)
    if isinstance(model, str):              # If string, convert to lower-case for internal handling
        model = model.lower()
    else:
        raise ValueError("The model argument must be a `str` object.")

    # forcing model to be 'linear' (used by ee_robust_regression)
    if assert_linear_model and model != 'linear':
        raise ValueError("The selected estimating equation only supports linear regression.")

    # Process the model transformations
    if model == 'linear':                   # If linear regression
        transform = identity                    # ... no transformation needed
    elif model == 'logistic':               # If logistic regression
        transform = inverse_logit               # ... expit (inverse_logit) transformation
    elif model == 'poisson':                # If Poisson regression
        transform = np.exp                      # ... exponential transformation
    else:                                   # Else results in error
        raise ValueError("Invalid input:", model,
                         ". Please select: 'linear', 'logistic', or 'poisson'.")
    return transform


def _inverse_link_(betax, link):
    """Internal function to return the evaluated inverse link and derivative of the inverse link.

    Parameters
    ----------
    betax : ndarray, list, array
        Parameter values
    link : str
        Specified link function
    """
    # Distributions not implemented: power, inverse power
    if link == 'identity':
        py = identity(betax)                    # Inverse link
        dpy = 1                                 # Derivative of inverse link
    elif link == 'log':
        py = np.exp(betax)                      # Inverse link
        dpy = py                                # Derivative of inverse link
    elif link in ['logistic', 'logit']:
        py = inverse_logit(betax)               # Inverse link
        dpy = py * (1 - py)                     # Derivative of inverse link
    elif link == 'inverse':
        py = 1 / betax                          # Inverse link
        dpy = -1 / (betax**2)                   # Derivative of inverse link
    elif link == 'loglog':
        py = np.exp(-1*np.exp(-betax))          # Inverse link
        dpy = -np.exp(-betax - np.exp(-betax))  # Derivative of inverse link
    elif link == 'cloglog':
        py = 1 - np.exp(-1*np.exp(betax))       # Inverse link
        dpy = np.exp(betax - np.exp(betax))     # Derivative of inverse link
    elif link == 'probit':
        # py = norm.cdf(betax)                  # Inverse link
        # dpy = norm.pdf(betax)                 # Derivative of inverse link
        # Distributions compatible with autodiff
        py = standard_normal_cdf(x=betax)       # Inverse link
        dpy = standard_normal_pdf(x=betax)      # Derivative of inverse link
    elif link in ['cauchit', 'cauchy']:
        # py = cauchy.cdf(betax)                # Inverse link
        # dpy = cauchy.pdf(betax)               # Derivative of inverse link
        # Distributions by-hand for autodiff
        py = (1/np.pi)*np.arctan(betax) + 0.5   # Inverse link
        dpy = 1 / (np.pi*(1 + betax**2))        # Derivative of inverse link (by-hand)
    elif link in ['square_root', 'sqrt']:
        py = betax**2                           # Inverse link
        dpy = 2 * betax                         # Derivative of inverse link
    else:
        raise ValueError("The provided link function `" + str(link)
                         + "` is not valid")
    return py, dpy


def _distribution_variance_(dist, mu, hyperparameter=None, alpha=None):
    """Internal function to return the distribution variance for GLM specifications.

    Parameters
    ----------
    dist : str
        Distribution
    mu :
        Prediction
    hyperparameter : int, float, None, optional
        Hyperparameter for the Tweedie distribution
    alpha : int, float, None, optional
        Hyperparameter for gamma or negative-binomial
    """
    if dist in ['normal', 'gaussian']:
        v = 1
    elif dist == 'poisson':
        v = mu
    elif dist in ['binomial', 'bin', 'bernoulli']:
        v = mu - mu**2
    elif dist == 'gamma':
        v = mu**2
    elif dist in ['negative_binomial', 'nb']:
        v = mu + alpha*(mu**2)
    elif dist in ['inverse_normal', 'inverse_gaussian']:
        v = mu**3
    elif dist == 'tweedie':
        if 0 > hyperparameter:
            raise ValueError("The Tweedie distribution requires the "
                             "hyperparameter to be non-negative (>0)")
        v = mu**hyperparameter
    else:
        raise ValueError("The distribution '" + str(dist) + "' was specified, but only the following "
                         "distributions are supported: " +
                         "'normal', 'poisson', 'binomial', 'gamma', 'inverse_normal', 'tweedie'.")
    return v


def _bridge_penalty_(theta, gamma, penalty, n_obs, center):
    r"""Internal use function to calculate the corresponding penalty term. The penalty term formula is based on the
    bridge penalty, where LASSO is :math:`\gamma = 1` and ridge is :math:`\gamma = 2`. The penalty term is defined for
    :math:`\gamma > 0` but :math:`\gamma < 1` requires special optimization.

    Note
    ----
    All penalties are scaled by the number of observations.

    The penalty term for the score function (first derivative) is:

    .. math::

        \lambda \gamma | \theta |^{\gamma - 1} sign(\theta)

    where :math:`\lambda` is the (scaled) penalty, :math:`\gamma` is the hyperparameter for the bridge penalty, and
    :math:`\theta` are the regression coefficients.

    Parameters
    ----------
    theta : ndarray, list, vector
        Regression coefficients to penalize. ``theta`` in this case consists of b values.
    gamma : float, int
        Hyperparameter for the bridge penalty, defined for :math:`\gamma > 0`. Notice that :math:`\gamma = 1`
        corresponds to LASSO, and :math:`\gamma = 2` corresponds to ridge.
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consist of a single value or b values (to match the length of ``theta``).
    n_obs : int
        Number of observations. Used to rescale the penalty terms
    center : ndarray, list, vector
        Center point to penalize towards

    Returns
    -------
    ndarray
    """
    # Checking the penalty term is valid
    check_penalty_shape(theta=theta, penalty=penalty, center=center)

    # Checking a valid hyperparameter is being provided
    if gamma < 1:
        raise ValueError("L_{gamma} for `gamma` < 1 is not currently able to be supported with estimating equations "
                         "evaluated using numerical methods.")
    # Warning about the bread for problematic hyperparameters
    if gamma < 2:
        warnings.warn("The estimating equation for chosen penalized regression model is not always differentiable. "
                      "Therefore, the bread matrix is not always defined for finite samples, and the sandwich should "
                      "not be used to estimate the variance.",
                      UserWarning)

    # Calculating the penalties
    penalty_scaled = penalty / (gamma * n_obs)
    penalty_terms = penalty_scaled * gamma * (np.abs(theta - center)**(gamma-1)) * np.sign(theta - center)
    return penalty_terms


def _dlasso_penalty_(theta, penalty, s, n_obs, center):
    r"""Internal use function to calculate the corresponding penalty term. The penalty term formula is based on the
    differentiable LASSO

    Parameters
    ----------
    theta : ndarray, list, vector
        Regression coefficients to penalize. ``theta`` in this case consists of b values.
    penalty : int, float, ndarray, list, vector
        Penalty term to apply to all coefficients (if only a integer or float is provided) or the corresponding
        coefficient (if a list or vector of integers or floats is provided). Note that the penalty term should either
        consists of a single value or b values (to match the length of ``theta``).
    s : float
        Hyperparameter for dLASSO scaling
    n_obs : int
        Number of observations. Used to rescale the penalty terms
    center : ndarray, list, vector
        Center point to penalize towards

    Returns
    -------
    ndarray
    """
    # Checking the penalty term is the correct shape
    check_penalty_shape(theta=theta, penalty=penalty, center=center)

    # Checking a valid hyperparameter is being provided
    if s < 0:
        raise ValueError("`s` must be greater than zero for the approximate LASSO")

    # Calculating the penalties
    penalty_scaled = penalty / n_obs
    theta_centered = theta - center
    penalty_terms = penalty_scaled * (2 * standard_normal_cdf(theta_centered / s)
                                      + 2 * (theta_centered / s) * standard_normal_pdf(theta_centered / s)
                                      - 1)
    return penalty_terms
