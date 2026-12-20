\name{chemo-package}
\alias{chemo-package}
\alias{chemo}
\docType{package}
\title{Multivariate statistics: PCA, PLS, OPLS and their validation}
\description{
R interface to the Rust library massrust-chemo. Models are fitted in Rust;
R turns formulas, data frames and factors into matrices and labels.

Fitting: \code{\link{pca}}, \code{\link{pls}} (PLS, PLS-DA),
\code{\link{opls}} (OPLS, OPLS-DA), \code{\link{opls_ep}} (paired designs),
multilevel PLS-DA / OPLS-DA through a formula \code{y ~ . | subject} or the
\code{subject} argument, \code{\link{o2pls}}, \code{\link{mbpls}} and
\code{\link{consensus_opls}} (consensus OPLS-DA).

Validation: SIMCA-style cross-validation (seven interleaved segments by
default), \code{\link{permutation_test}}, \code{\link{cv_anova}},
\code{\link{jackknife}}, Hotelling T2 and DModX (\code{\link{diagnostics}}).

Variable importance: \code{\link{vip}}, \code{\link{s_plot}},
\code{\link{selectivity_ratio}} and \code{\link{smc}}.

Plots: \code{\link{plot.chemo_model}} (overview, scores with the T2
ellipse, loadings, S-plot, VIP, summary, outliers, predictions,
coefficients, block contributions), and plots of permutation tests and of
selectivity ratio / sMC.

QC and filters: \code{\link{qc_correct}} (LOWESS drift and batch
correction from pooled QC injections), \code{\link{batch_correct}}, QC RSD,
D-ratio, missing-value and blank filters.

Missing values (\code{NA}) are allowed in X and handled by NIPALS. Fitted
models carry their Rust state as JSON (\code{\link{model_to_json}}), so they
survive \code{saveRDS} and can be read by Rust programs.

Scaling names: \code{"none"}, \code{"center"}, \code{"pareto"},
\code{"uv"} (unit variance), \code{"uv_uncentred"},
\code{"pareto_uncentred"}.

Cross-validation (\code{cv}): \code{0} or \code{NULL} for none, a number of
interleaved segments, or a segment number (from 1) per observation.

The function names \code{opls} and \code{pca} also exist in other packages
(ropls); use \code{chemo::opls} when both are attached.
}
\keyword{package}
