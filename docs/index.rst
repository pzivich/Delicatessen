.. image:: images/delicatessen_header.png

Delicatessen
=====================================

``delicatessen`` is a one-stop shop for all your sandwich (variance) needs. This Python 3.10+ library supports
simultaneous estimation of parameters expressed as estimating equations, which is a general statistical framework for
estimating unknown parameters. This framework is also commonly referred to as M-estimation, Z-estimation, or
Generalized Method of Moments.

Here, we provide a brief overview of estimating equations. For a more detailed introduction, please refer to
`Ross et al. (2024) <https://pubmed.ncbi.nlm.nih.gov/38423105/>`_,
`Stefanski & Boos (2002) <https://www.jstor.org/stable/3087324>`_,
or `Boos & Stefanski (2013) <https://link.springer.com/book/10.1007/978-1-4614-4818-1>`_. Estimating equations were
originally developed to study the large sample properties of robust statistics. However, many common large-sample
statistics can be expressed with estimating equations, so this framework provides a unified structure and a streamlined
approach to estimation. Let the parameter of interest be the vector :math:`\theta = (\theta_1, \theta_2, ..., \theta_v)`
and data is observed for :math:`n` units :math:`O_1, O_2, …, O_n`. An M-estimator or Z-estimator, :math:`\hat{\theta}`,
is the solution to the estimating equation :math:`\sum_{i=1}^{n} \psi(O_i, \hat{\theta}) = 0` where :math:`\psi` is a
valid, user-specified :math:`v \times 1`-dimension estimating function. This construction provides a convenient and
automatic method of calculating large-sample variance estimators via the empirical sandwich variance estimator:

.. math::

    V_n(O,\hat{\theta}) = B_n(O,\hat{\theta})^{-1} M_n(O,\hat{\theta}) \left(B_n(O,\hat{\theta})^{-1}\right)^T

where the 'bread' is

.. math::

    B_n(O,\hat{\theta}) = n^{-1} \sum_{i=1}^n - \nabla \psi(O_i, \hat{\theta}),

:math:`\nabla` denotes the gradient (i.e., the vector of corresponding partial derivatives), and the 'meat' or
'filling' is

.. math::

    M_n(O, \hat{\theta}) = n^{-1} \sum_{i=1}^n \psi(O_i, \hat{\theta}) \psi(O_i, \hat{\theta})^T

While estimating equations are general in their setup, their practical application can be hindered by the corresponding
derivative and matrix calculations. To circumvent these barriers, ``delicatessen`` automates the entire estimation
procedure. One only needs to specify the data and the estimating functions and ``delicatessen`` does the rest.

The following description is a high-level overview of how ``delicatessen`` operates. The user specifies a
:math:`v \times n` array of estimating function(s). This array is provided to either the ``MEstimator`` class object
or ``GMMEstimator`` class object. The difference between these objects is how the underlying parameters are estimated
(``MEstimator`` uses root-finding algorithms, while ``GMMEstimator`` uses minimization algorithms). Regardless, either
estimator class object solves for :math:`\hat{\theta}`. After solving for the estimates, the bread is computed (either
through numerical approximation or automatic differentiation) and the meat is calculated via the outer product. Finally,
the empirical sandwich variance is computed. From this, one can compute confidence intervals, P-values, S-values,
confidence bands, or other inferential summaries.

If you are an R user, the R analog of ``delicatessen`` is ``geex``
(`Saul & Hudgens (2020) <https://bsaul.github.io/geex/>`_). An advantage of switching over to Python and using
``delicatessen`` is that a variety of pre-built estimating functions are offered by default,  as well as custom
estimating functions.

Installation:
-------------

To install ``delicatessen``, use the following command in terminal or command prompt

``python -m pip install delicatessen``

The only two dependencies for ``delicatessen`` are: ``NumPy``, ``SciPy``.

While ``pandas`` and ``matplotlib`` are not dependencies, several examples throughout the documentation use these
packages. To replicate the tests in ``tests/`` you will need to also install ``pandas``, ``statsmodels``, ``lifelines``,
``scikit-learn`` and ``pytest`` (but these are not necessary for use of the package).

Citation:
-------------
Please use the following citation for ``delicatessen``:
Zivich PN, Klose M, Cole SR, Edwards JK, & Shook-Sa BE. (2022). Delicatessen: M-Estimation in Python.
*arXiv preprint arXiv:2203.11300*. `URL <https://arxiv.org/abs/2203.11300>`_

.. code-block:: text

   @article{zivich2022,
     title={Delicatessen: M-estimation in Python},
     author={Zivich, Paul N and Klose, Mark and Cole, Stephen R and Edwards, Jessie K and Shook-Sa, Bonnie E},
     journal={arXiv preprint arXiv:2203.11300},
     year={2022}
   }

Contents:
-------------------------------------

.. toctree::
  :maxdepth: 3

  Basics.rst
  Custom-EE
  Optimization Advice <Optimization Advice.rst>
  Wrap-Utility
  Examples/index
  Reference/index
  Create a GitHub Issue <https://github.com/pzivich/Delicatessen/issues>


Code and Issue Tracker
-----------------------------

Please report bugs, issues, or feature requests on GitHub
at `pzivich/Delicatessen <https://github.com/pzivich/Delicatessen/>`_.

Otherwise, you may contact me via email (gmail: zivich.5).

References
-----------------------------

Boos DD, & Stefanski LA. (2013). M-estimation (estimating equations). In *Essential Statistical Inference*
(pp. 297-337). Springer, New York, NY.

Saul BC, & Hudgens MG. (2020). The Calculus of M-Estimation in R with geex. *Journal of Statistical Software*,
92(2).

Stefanski LA, & Boos DD. (2002). The calculus of M-estimation. *The American Statistician*, 56(1), 29-38.

Ross RK, Zivich PN, Stringer JSA, & Cole SR. (2024). M-estimation for common epidemiological measures: introduction and
applied examples. *International Journal of Epidemiology*, 53(2), dyae030.

Zivich PN, Klose M, Cole SR, Edwards JK, & Shook-Sa BE. (2022). Delicatessen: M-Estimation in Python.
*arXiv preprint arXiv:2203.11300*.
