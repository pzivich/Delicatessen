#####################################################################################################################
# Functions to raise common errors across functionalities
#####################################################################################################################

import inspect
import numpy as np


def check_alpha_level(alpha):
    """Error checking function to verify :math:`alpha` is between [0,1].

    Parameters
    ----------
    alpha : float
        User-provided alpha value

    Returns
    -------
    None
    """
    if not 0 < alpha < 1:
        raise ValueError("`alpha` must be 0 < a < 1")


def check_variance_is_not_none(variance):
    """Error checking function to verify variance was successfully estimated.

    Parameters
    ----------
    variance : float, ndarray, None
        Internally computed variance

    Returns
    -------
    None
    """
    if variance is None:
        raise ValueError("Either theta has not been estimated yet, or there is a np.nan in the bread matrix. "
                         "Therefore, confidence_intervals() cannot be called.")


def check_penalty_shape(theta, penalty, center):
    """Error checking function to verify provided penalty terms are valid.

    Parameters
    ----------
    theta : float, ndarray
        Parameters to be estimate for a regression model
    penalty : ndarray
        User-provided penalty terms
    center : ndarray
        User-provided place to penalize parameters towards

    Returns
    -------
    None
    """
    # Checking the penalty term is correct shape
    if penalty.size != 1:
        if penalty.shape[0] != len(theta):
            raise ValueError("The penalty term must be either a single number or the same length as theta.")

    # Checking the penalty center is correct shape
    if center.size != 1:
        if center.shape[0] != len(theta):
            raise ValueError("The center term must be either a single number or the same length as theta.")

    # Checking the penalty term is non-negative
    if np.any(penalty < 0):
        raise ValueError("All penalty terms must be non-negative")


def check_survival_data_valid(delta, time):
    """Error checking function to verify input survival data is valid.

    Parameters
    ----------
    delta : ndarray
        User-provided event indicator
    time : ndarray
        User-provided times

    Returns
    -------
    None
    """
    delta_no_nan = delta[~np.isnan(delta)]
    if not np.isin(delta_no_nan, [0, 1]).all():
        raise ValueError("All non-missing event indicator values must be either zero or one for survival models.")

    time_no_nan = time[~np.isnan(time)]
    if not np.where(time_no_nan > 0, 1, 0).all():
        raise ValueError("All non-missing observed times must be non-negative for survival models.")


def check_psi_format(stacked_equations):
    """Error checking for the format of the supplied estimating functions. Particularly that the psi function is
    constructed as we expect it to be.

    Parameters
    ----------
    stacked_equations : function, callable
        Function that returns a `v`-by-`n` NumPy array of the estimating equations. See provided examples in the
        documentation for how to construct a set of estimating equations.

    Returns
    -------
    None
    """
    if not callable(stacked_equations):
        raise TypeError("`stacked_equations` must be a function, but an object of type "
                        + type(stacked_equations).__name__ + " was provided.")

    try:
        sign = inspect.signature(stacked_equations)
    except (TypeError, ValueError):          # some built-in callables have no inspectable signature
        raise TypeError("The arguments of `stacked_equations` could not be inspected, so delicatessen cannot confirm "
                        "that it accepts an argument named `theta`. This can happen with compiled or built-in "
                        "functions. Instead, wrap it in a Python function, for example "
                        "`def psi(theta): return your_function(theta)`.")

    p = sign.parameters.get("theta")
    if p is None or p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
        msg = ("`stacked_equations` must have an argument named `theta`, because it is called as "
               "`stacked_equations(theta=...)`, but its signature is " + str(sign) +
               ". Instead, define it as `def psi(theta): ...` or `lambda theta: ...`.")
        if any(q.kind in (q.VAR_POSITIONAL, q.VAR_KEYWORD) for q in sign.parameters.values()):
            msg += (" If it is wrapped by a decorator, apply `functools.wraps` in the decorator so that the "
                    "original signature is visible.")
        raise TypeError(msg)
