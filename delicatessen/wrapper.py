import numpy as np

from delicatessen.estimation import MEstimator, GMMEstimator


class WaxPaperMEstimator:
    """Configuration template for higher-level interfaces based on MEstimator. This class is meant to provide a
    template for designing tools that use `delicatessen.MEstimator` for estimation. The motivation is to provide a
    unified framework for how developers and users can change or adapt model estimation steps across different packages
    that rely on `delicatessen` for the actual estimation but want to provide a higher-level interfaces. This can also
    be used to design wrapper tools for certain estimators a research group might regularly apply.

    # TODO add a table detailing all the options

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
        [...]
        """
        # Error handling
        if self.estimator is None:
            raise ValueError("_fit_estimator_() must be called before _process_estimator_()")

        # Extracting the organized results
        return _process_estimator_(estimator=self.estimator, null=self.null, alpha=self.alpha)

    def show_options(self):
        # TODO function to display all meta parameters being used
        print("...details...")


class WaxPaperGMMEstimator:
    """Configuration template for higher-level interfaces based on GMMEstimator. This class is meant to provide a
    template for designing tools that use `delicatessen.GMMEstimator` for estimation. The motivation is to provide a
    unified framework for how developers and users can change or adapt model estimation steps across different packages
    that rely on `delicatessen` for the actual estimation but want to provide a higher-level interfaces. This can also
    be used to design wrapper tools for certain estimators a research group might regularly apply.

    # TODO add a table detailing all the options

    Returns
    -------
    None
    """
    # TODO function to display all meta parameters being used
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
        [...]
        """
        # Error handling
        if self.estimator is None:
            raise ValueError("_fit_estimator_() must be called before _process_estimator_()")

        # Extracting the organized results
        return _process_estimator_(estimator=self.estimator, null=self.null, alpha=self.alpha)

    def show_options(self):
        # TODO function to display all meta parameters being used
        print("...details...")


def _process_estimator_(estimator, null, alpha):
    """Common hidden function to process an M-estimator or GMM-estimator

    Returns
    -------
    [...]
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
