\name{pls}
\alias{pls}
\alias{pls.default}
\alias{pls.formula}
\alias{opls}
\alias{opls.default}
\alias{opls.formula}
\title{PLS and OPLS regression and discriminant analysis}
\description{
PLS and OPLS of a numeric response, or PLS-DA and OPLS-DA when \code{y} is
a factor or character vector (OPLS-DA with \eqn{G} classes has \eqn{G - 1}
predictive components). With \code{subject} (or a formula
\code{y ~ . | subject}) the multilevel model of the within-subject
variation is fitted, cross-validated by whole subjects.
}
\usage{
pls(x, ...)
\method{pls}{default}(x, y, ncomp = NULL, scaling = "uv", y_scaling = "uv", cv = 7,
    subject = NULL, missing = c("rescale", "zero"), alpha = 0.05, tol = 1e-12,
    max_iter = 10000L, keep_data = TRUE, ...)
\method{pls}{formula}(formula, data, ...)

opls(x, ...)
\method{opls}{default}(x, y, ortho = NULL, pred = NULL, scaling = "uv",
    y_scaling = "uv", cv = 7, subject = NULL, missing = c("rescale", "zero"),
    alpha = 0.05, tol = 1e-12, max_iter = 10000L, keep_data = TRUE, ...)
\method{opls}{formula}(formula, data, ...)
}
\arguments{
  \item{x}{Numeric matrix or data frame of predictors.}
  \item{y}{Numeric vector or matrix, or a factor / character vector of classes.}
  \item{formula}{\code{y ~ terms} or \code{y ~ terms | subject}; \code{.}
    excludes the subject column.}
  \item{data}{Data frame for the formula.}
  \item{ncomp}{Number of PLS components; \code{NULL} selects them by cross-validation.}
  \item{ortho}{Number of orthogonal components; \code{NULL} selects them as ropls does.}
  \item{pred}{Number of predictive components; \code{NULL} takes the rank of Y.}
  \item{scaling, y_scaling}{Scaling of X and Y.}
  \item{cv}{Cross-validation segments.}
  \item{subject}{Subject of each observation, for a multilevel model.}
  \item{missing}{Scores of rows with missing values (see \code{\link{pca}}).}
  \item{alpha}{Level of the T2 and DModX limits.}
  \item{tol, max_iter}{NIPALS convergence tolerance and iteration limit.}
  \item{keep_data}{Keep the data in the model for \code{\link{permutation_test}}.}
  \item{...}{Passed to the default method.}
}
\value{A model of class \code{chemo_pls}, \code{chemo_plsda},
  \code{chemo_opls}, \code{chemo_oplsda}, \code{chemo_multilevel_plsda} or
  \code{chemo_multilevel_oplsda}, with scores, loadings, weights,
  coefficients, R2X, R2Y, Q2, VIP, fitted and cross-validated predictions,
  CV-ANOVA, RMSEE and RMSECV, T2 and DModX; OPLS models add orthogonal
  components and S-plot values (\code{p_cov}, \code{p_corr}).}
\examples{
set.seed(1)
x <- matrix(rnorm(400), 40)
y <- x[, 1] + rnorm(40, sd = 0.3)
m <- opls(x, y, ortho = 1)
summary(m)
cls <- factor(ifelse(y > 0, "high", "low"))
da <- opls(x, cls)
table(predict(da, x, type = "class"), cls)
}
