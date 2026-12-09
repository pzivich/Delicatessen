import numpy as np


def prep_vector(x, name, n_obs=None):
    """Internal use function to convert inputs into a 1-dimensional vector. Returns the input as a NumPy 1D vector.

    Parameters
    ----------
    x : ndarray, list, vector
        Input vector to convert into corresponding NumPy data type for later use
    name : str
        Variable name for printing error outputs accordingly
    n_obs : int, None, optional
        Number of observations in the data. Used for an additional check to verify expected number matches with others.
        This function is used when there are multiple vectors or matrices in an estimating function

    Returns
    -------
    ndarray
    """
    # Converting to array
    x_array = np.asarray(x)

    # Some error checking procedures regarding shape and size
    if x_array.ndim != 1:
        raise ValueError("`" + name + "` must be a one-dimensional vector, "
                         "but an input with shape " + str(x_array.shape) + " was provided.")
    if n_obs is not None and x_array.shape[0] != n_obs:
        raise ValueError("`" + name + "` has " + str(x_array.shape[0]) + " observations, but " + str(n_obs)
                         + " were expected from the other data inputs.")

    # Returning the processed 1D vector
    return x_array


def prep_matrix(X, name, n_obs=None):
    """Internal use function to convert inputs into a 2-dimensional matrix. Returns the input as a NumPy 2D vector.

    Parameters
    ----------
    X : ndarray, list, vector
        Input matrix to convert into corresponding NumPy data type for later use
    name : str
        Variable name for printing error outputs accordingly
    n_obs : int, None, optional
        Number of observations in the data. Used for an additional check to verify expected number matches with others.
        This function is used when there are multiple vectors or matrices in an estimating function

    Returns
    -------
    ndarray
    """
    # Converting to array
    X_array = np.asarray(X)

    # Some error checking procedures regarding shape and size
    if X_array.ndim != 2:
        raise ValueError("`" + name + "` must be a two-dimensional vector (rows are observations, columns are "
                        "variables), but an input with shape " + str(X_array.shape) + " was provided.")
    if n_obs is not None and X_array.shape[0] != n_obs:
        raise ValueError("`" + name + "` has " + str(X_array.shape[0]) + " rows, but " + str(n_obs)
                         + " observations were expected from the other data inputs.")

    # Returning the processed 2D vector
    return X_array


def generate_weights(weights, n_obs, allow_matrix=False):
    """Internal use function to return the weights assigned to each observation. Returns a vector of 1's when no
    weights are provided. Otherwise, converts provided vector into a numpy array.

    Parameters
    ----------
    weights : None, ndarray, list
        Vector of weights, or None if no weights are provided
    n_obs : int
        Number of observations in the data
    allow_matrix : bool, optional
        Whether to allow for a matrix of weights. Most functions expect a 1D vector of weights, but some time-varying
        models allow for a 2D matrix of weights instead. This argument handles whether to allow 2D

    Returns
    -------
    ndarray
    """
    # Handle if no weight is provided by setting weights to all ones
    if weights is None:                                         # If weights is unspecified
        w = np.ones(n_obs)                                      # ... assign weight of 1 to all observations

    # Otherwise convert input array into correct data format
    else:
        w = np.asarray(weights)                                 # Convert to initial array for dimension checks
        if w.ndim == 0:                                         # Catch if weight is constant value for everyone
            w = np.full(n_obs, w, dtype=float)                  # ... then convert to corresponding array
        elif allow_matrix and w.ndim == 2 and w.shape[1] > 1:   # Allow for matrix of weights (e.g., ee_plogit)
            w = prep_matrix(w, name='weights', n_obs=n_obs)     # ... checks rows and columns
        else:                                                   # Otherwise will be a 1D vector
            w = prep_vector(w, name='weights', n_obs=n_obs)     # ... and applying that conversion here

    # Return the processed weights
    return w

