import pytest

from delicatessen.wrapper import WaxPaperMEstimator, WaxPaperGMMEstimator


class TestWaxPaper:

    def test_mestimator_attributes(self):
        # Currently don't have a better idea, so just checking that has all of its instances
        wp_m = WaxPaperMEstimator()
        wp_m.solver
        wp_m.maxiter
        wp_m.tolerance
        wp_m.deriv_method
        wp_m.dx
        wp_m.allow_pinv
        wp_m.alpha
        wp_m.null

    def test_gmmestimator_attributes(self):
        # Currently don't have a better idea, so just checking that has all of its instances
        wp_m = WaxPaperGMMEstimator()
        wp_m.overid_maxiter
        wp_m.overid_tolerance
        wp_m.solver
        wp_m.maxiter
        wp_m.tolerance
        wp_m.deriv_method
        wp_m.dx
        wp_m.allow_pinv
        wp_m.alpha
        wp_m.null
