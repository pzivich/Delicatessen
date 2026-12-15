import numpy as np

from delicatessen.estimation import MEstimator, GMMEstimator


class WaxPaperMEstimator:
    r"""Configuration template for higher-level interfaces based on MEstimator. This class is meant to provide a
    template for designing tools that use `delicatessen.MEstimator` for estimation. The motivation is to provide a
    unified framework for how developers and users can change or adapt model estimation steps across different packages
    that rely on `delicatessen` for the actual estimation but want to provide a higher-level interfaces. This can also
    be used to design wrapper tools for certain estimators a research group might regularly apply.

    The following is a table of each optional parameter that can be modified in the configuration class

    .. list-table::
       :widths: 25 50 25
       :header-rows: 1

       * - Keyword
         - Description
         - Default Value
       * - ``solver``
         - Method used for root-finding
         - ``'lm'``
       * - ``maxiter``
         - Maximum number of iterations for the root-finding procedure
         - ``5000``
       * - ``tolerance``
         - Error tolerance for the root-finding procedure
         - ``1e-9``
       * - ``deriv_method``
         - Method used for compute the derivatives for the bread matrix
         - ``'approx'``
       * - ``dx``
         - Approximation error for finite-difference derivatives
         - ``'1e-9'``
       * - ``allow_pinv``
         - Whether to allow for the Moore-Penrose pseudo-inverse for matrices
         - ``True``
       * - ``alpha``
         - Alpha value for confidence intervals or significance testing
         - ``0.05``
       * - ``null``
         - Null or reference value for significance tests
         - ``0.``

    Additionally, the class comes with the ``estimator`` object, which stores the ``MEstimator`` object after the
    ``_fit_estimator_`` function is called.

    There are two internal (hidden) functions that are helpful when constructing a new class object from this base
    class. The first is ``_fit_estimator_(psi, initial_values, subset=None, finite_correction=None)`` which fits
    the M-estimator. The second is ``_process_results_()`` which organizes the results from a fitted M-estimator
    object into a simple summary table. Both these functions are helpful for internally applying the M-estimators and
    are not intended for user-access of the configured estimator.

    For further details on constructing new classes using this object, see the Wax-Paper documentation page.

    Returns
    -------
    None
    """
    # Default parameter settings (can be over-written)
    solver = 'lm'                         # Default solving method for root-finding
    maxiter = 5000                        # Default maximum iterations for root-finding
    tolerance = 1e-9                      # Default tolerance for root-finding
    deriv_method = 'approx'               # Default differentiation method for sandwich
    dx = 1e-9                             # Default approximation distance for sandwich
    allow_pinv = True                     # Default to allow for the pseudo-inverse of the bread
    alpha = 0.05                          # Save designated alpha for statistical inference
    null = 0.                             # Save designated null value for statistical inference

    # Storage (should not be over-written)
    estimator = None                      # Storage of the M-estimator for developer or user access

    def _fit_estimator_(self, psi, initial_values, subset=None, finite_correction=None):
        """Fit the corresponding M-estimator for the provided estimating functions and initial starting values.

        Parameters
        ----------
        psi
        initial_values

        Returns
        -------
        None
        """
        # Set up the M-estimator based on inputs
        estr = MEstimator(stacked_equations=psi,                 # Instantiate the MEstimator class with EFs
                          init=initial_values,                   # ... give the initial values for root-finding
                          subset=subset,                         # ... whether to optimize over only a subset
                          finite_correction=finite_correction)   # ... whether to apply finite correction to variance

        # Root-finding Procedure
        estr.estimate(solver=self.solver,                        # Root-finding algorithm to call
                      maxiter=self.maxiter,                      # ... maximum number of iterations to use
                      tolerance=self.tolerance,                  # ... error tolerance for the root-finding procedure
                      deriv_method=self.deriv_method,            # ... method to compute derivatives
                      dx=self.dx,                                # ... approximation error for derivatives
                      allow_pinv=self.allow_pinv)                # ... whether to allow for the pseudo-inverse

        # Updating stored estimator
        self.estimator = estr

    def _process_results_(self):
        """Process some common outputs from the estimator into an array. Labels for that array are also provided. These
        can be organized for easy display.

        Returns
        -------
        Array, list
            Returns a 2D array of the outputs and a list, where the list is the name of each of the corresponding
            columns of the 2D array
        """
        # Error handling
        if self.estimator is None:
            raise ValueError("_fit_estimator_() must be called before _process_estimator_()")

        # Extracting the organized results
        return _process_estimator_(estimator=self.estimator, null=self.null, alpha=self.alpha)

    def show_options(self):
        """Prints the current options set for the M-estimator to the console.

        Returns
        -------
        None
        """
        print("Options applied to M-estimator")
        print("--------------------------------------------------------------")
        fmt = "Solving algorithm: {:>10} | Max Iterations:     {:>10}"
        print(fmt.format(self.solver, self.maxiter))
        fmt = "Solving tolerance: {:>10} | Allow P-Inverse:    {:>10}"
        print(fmt.format(self.tolerance, self.allow_pinv))
        fmt = "Derivative Method: {:>10} | Deriv Approx:       {:>10}"
        print(fmt.format(self.deriv_method, self.dx))
        fmt = "Alpha:             {:>10} | Null:               {:>10}"
        print(fmt.format(self.alpha, self.null))
        print("--------------------------------------------------------------")


class WaxPaperGMMEstimator:
    """Configuration template for higher-level interfaces based on GMMEstimator. This class is meant to provide a
    template for designing tools that use `delicatessen.GMMEstimator` for estimation. The motivation is to provide a
    unified framework for how developers and users can change or adapt model estimation steps across different packages
    that rely on `delicatessen` for the actual estimation but want to provide a higher-level interfaces. This can also
    be used to design wrapper tools for certain estimators a research group might regularly apply.

    The following is a table of each optional parameter that can be modified in the configuration class

    .. list-table::
       :widths: 25 50 25
       :header-rows: 1

       * - Keyword
         - Description
         - Default Value
       * - ``overid_maxiter``
         - Maximum number of iterations for over-identified settings
         - ``10``
       * - ``overid_tolerance``
         - Error tolerance for the over-identified fitting procedure
         - ``1e-9``
       * - ``solver``
         - Method used for minimization
         - ``'bfgs'``
       * - ``maxiter``
         - Maximum number of iterations for the minimization procedure
         - ``5000``
       * - ``tolerance``
         - Error tolerance for the minimization procedure
         - ``1e-9``
       * - ``deriv_method``
         - Method used for compute the derivatives for the bread matrix
         - ``'approx'``
       * - ``dx``
         - Approximation error for finite-difference derivatives
         - ``'1e-9'``
       * - ``allow_pinv``
         - Whether to allow for the Moore-Penrose pseudo-inverse for matrices
         - ``True``
       * - ``alpha``
         - Alpha value for confidence intervals or significance testing
         - ``0.05``
       * - ``null``
         - Null or reference value for significance tests
         - ``0.``

    Additionally, the class comes with the ``estimator`` object, which stores the ``GMMEstimator`` object after the
    ``_fit_estimator_`` function is called.

    There are two internal (hidden) functions that are helpful when constructing a new class object from this base
    class. The first is ``_fit_estimator_(psi, initial_values, subset=None, finite_correction=None)`` which fits
    the GMM-estimator. The second is ``_process_results_()`` which organizes the results from a fitted GMM-estimator
    object into a simple summary table. Both these functions are helpful for internally applying the GMM-estimators and
    are not intended for user-access of the configured estimator.

    For further details on constructing new classes using this object, see the Wax-Paper documentation page.

    Returns
    -------
    None
    """
    # Default parameter settings (can be over-written)
    overid_maxiter = 10
    overid_tolerance = 1e-9
    solver = 'bfgs'                       # Default solving method for minimization
    maxiter = 5000                        # Default maximum iterations for minimization
    tolerance = 1e-9                      # Default tolerance for minimization
    deriv_method = 'approx'               # Default differentiation method for sandwich
    dx = 1e-9                             # Default approximation distance for sandwich
    allow_pinv = True                     # Default to allow for the pseudo-inverse of the bread
    alpha = 0.05                          # Save designated alpha for statistical inference
    null = 0.                             # Save designated null value for statistical inference

    # Storage (should not be over-written)
    estimator = None                      # Storage of the M-estimator for developer or user access

    def _fit_estimator_(self, psi, initial_values, subset=None, finite_correction=None):
        """Fit the corresponding M-estimator for the provided estimating functions and initial starting values.

        Parameters
        ----------
        psi
        initial_values

        Returns
        -------
        None
        """
        # Set up the M-estimator based on inputs
        estr = GMMEstimator(stacked_equations=psi,                   # Instantiate the MEstimator class with EFs
                            init=initial_values,                     # ... give the initial values for root-finding
                            subset=subset,                           # ... whether to optimize over only a subset
                            finite_correction=finite_correction,     # ... whether to apply finite correction to var
                            overid_maxiter=self.overid_maxiter,      # ... max iterations for over-identification
                            overid_tolerance=self.overid_tolerance)  # ... tolerance for over-identification

        # Root-finding Procedure
        estr.estimate(solver=self.solver,                        # Root-finding algorithm to call
                      maxiter=self.maxiter,                      # ... maximum number of iterations to use
                      tolerance=self.tolerance,                  # ... error tolerance for the root-finding procedure
                      deriv_method=self.deriv_method,            # ... method to compute derivatives
                      dx=self.dx,                                # ... approximation error for derivatives
                      allow_pinv=self.allow_pinv)                # ... whether to allow for the pseudo-inverse

        # Updating stored estimator
        self.estimator = estr

    def _process_results_(self):
        """Process some common outputs from the estimator into an array. Labels for that array are also provided. These
        can be organized for easy display.

        Returns
        -------
        Array, list
            Returns a 2D array of the outputs and a list, where the list is the name of each of the corresponding
            columns of the 2D array
        """
        # Error handling
        if self.estimator is None:
            raise ValueError("_fit_estimator_() must be called before _process_estimator_()")

        # Extracting the organized results
        return _process_estimator_(estimator=self.estimator, null=self.null, alpha=self.alpha)

    def show_options(self):
        """Prints the current options set for the GMM-estimator to the console.

        Returns
        -------
        None
        """
        print("Options applied to GMM-estimator")
        print("--------------------------------------------------------------")
        fmt = "Solving algorithm: {:>10} | Max Iterations:     {:>10}"
        print(fmt.format(self.solver, self.maxiter))
        fmt = "Solving tolerance: {:>10} | Allow P-Inverse:    {:>10}"
        print(fmt.format(self.tolerance, self.allow_pinv))
        fmt = "Derivative Method: {:>10} | Deriv Approx:       {:>10}"
        print(fmt.format(self.deriv_method, self.dx))
        fmt = "Alpha:             {:>10} | Null:               {:>10}"
        print(fmt.format(self.alpha, self.null))
        fmt = "OverID Iteration:  {:>10} | OverID Tolerance:   {:>10}"
        print(fmt.format(self.overid_maxiter, self.overid_tolerance))
        print("--------------------------------------------------------------")


def _process_estimator_(estimator, null, alpha):
    """Common hidden function to process an M-estimator or GMM-estimator into the corresponding results

    Returns
    -------
    Array, list
        Returns a 2D array of the outputs and a list, where the list is the name of each of the corresponding
        columns of the 2D array
    """
    # Extracting the key results (that show up in print_results)
    point = estimator.theta
    stderr = np.diag(estimator.variance)**0.5
    zscore = estimator.z_scores(null=null)
    ci = estimator.confidence_intervals(alpha=alpha)
    lower_ci = ci[:, 0]
    upper_ci = ci[:, 1]
    pval = estimator.p_values(null=null)
    sval = estimator.s_values(null=null)

    # Organizing the outputs a bit
    results = np.asarray([point, stderr, zscore, lower_ci, upper_ci, pval, sval]).T
    labels = ["Theta", "StdErr", "Z-score", "LCL", "UCL", "P-value", "S-value"]

    # Returning the outputs, leading with 2D array and then labels
    return results, labels
