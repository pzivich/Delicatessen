import numpy as np
from .estimating_equations.processing import prep_vector, prep_matrix


def start_regression(X, y, model):
    """Generate initial values for the optimization process with regression models.

    Parameters
    ----------
    X
    y
    model

    Returns
    -------

    """
    y = prep_vector(y, name='y')
    X = prep_matrix(X, name='X')

    intercept_col = np.where(np.all(X == 1, axis=0))[0]
    if intercept_col.size == 0:
        return [0., ]*X.shape[1]
    else:
        # modify intercept based on MODEL
        intercept = np.nanmean(y)
        return [intercept, ] + [0., ]*(X.shape[1] - 1)
