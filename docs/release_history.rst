Release History
***************

Version 1.1.0 (2026-12-07)
==========================

* Support for all actively maintained Python versions: 3.11, 3.12, 3.13, 3.14 and 3.15;
  support for the end-of-life versions (3.10 and earlier) is dropped.
* Packaging migrated to ``pyproject.toml`` (PEP 621, PEP 639 license metadata), the
  package is marked as typed (``py.typed``).
* The ``metric-learn`` dependency (unmaintained and incompatible with recent
  ``scikit-learn`` versions) is replaced by the new ``smote_variants.metric_learning``
  module implementing ITML, LSML and NCA. The learned metrics are identical to those
  of ``metric-learn`` for the same random states.
* Unused dependencies (``mkl``, ``keras``, ``statistics``) removed; ``tensorflow``
  (``DEAGO``) and ``matplotlib``/``seaborn`` (visualization) became optional extras
  (``deep``, ``visualization``, ``all``). Importing the package no longer imports them.
* Compatibility with ``scikit-learn`` 1.8 and 1.9: ``MOT2LD`` (the ``n_iter`` parameter
  of ``TSNE``), ``SMMO`` (singular covariance in ``QuadraticDiscriminantAnalysis``),
  removal of deprecated parameters (``SVC(probability=True)`` in ``SMOTE_PSO``,
  ``LogisticRegression(n_jobs=...)``). ``SMOTE_PSO`` computes the AUC from the SVM
  decision function, which can lead to slightly different results in rare cases of ties.
* The parallel evaluation with timeout no longer forks the multi-threaded process (the
  deprecated default on Linux before Python 3.14), it works with the ``forkserver`` and
  ``spawn`` start methods, and large results are no longer mistaken for timeouts.
* Importing the package no longer disables ``DeprecationWarning``\ s globally and no
  longer reseeds the global ``numpy`` random state.
* The ``ITML_mi`` and ``gmean`` metric learning methods used NCA instead of ITML due to
  a dispatching error; they use ITML now. ``ITML_mi`` weights the features by the square
  roots of the mutual informations symmetrically (the metric tensor was not symmetric),
  and ``gmean`` averages two different random priors (it used the same twice).
* ``random_state`` parameters accept ``numpy.random.Generator`` objects and numpy
  integers; ``E_SMOTE`` and ``LSML`` metric learning are now reproducible given the
  random state.

Version 0.7.1 (2022.09.16.)
===========================

* Query for oversamplers with `proportion` parameter added.

Version 0.7.0 (2022.09.11.)
===========================

* optimization of the parallelized evaluation framework
* final clean-up after refactoring

Version 0.6.0 (2022.08.20.)
===========================

* vectorized implementations for most of the techniques to boost performance
* a refactored and improved evaluation and model selection toolkit
* 100% test coverage
* 10.0 PEP8 conformancy (by pylint)
* polynom_fit_SMOTE split to 4 different techniques

Version 0.5.0 (2022.07.05.)
===========================

* heavy restructuring
* minor bug fixes
* addition of metric learning capabilities

Version 0.4.0 (2020.07.02.)
===========================

* code refactored to fulfil PEP8 standards
* minor bug fixes

Version 0.3.2 (2019.07.28.)
===========================

* ```OversamplingClassifier``` added for compatibility with ```sklearn``` ```Pipeline```.
* New example code added illustrating the use of ```OversamplingClassifier```.
* ```get_params``` fixed by adding the ```deep``` option.

Version 0.3.0 (2019.01.10.)
===========================

Stable release containing 85 oversamplers and model selection features.

Version 0.0.1 (2018.12.06.)
===========================

Initial release.
