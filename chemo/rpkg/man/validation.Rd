\name{permutation_test}
\alias{permutation_test}
\alias{print.chemo_permutation}
\alias{jackknife}
\alias{cv_anova}
\alias{vip}
\alias{s_plot}
\alias{diagnostics}
\title{Model validation and interpretation}
\description{
\code{permutation_test} refits the model on permuted responses (within
subjects for multilevel models, random sign flips for OPLS-EP) and compares
R2Y and Q2 with their permutation distributions; the refits use the model's
own options and numbers of components (for consensus OPLS the block weights
are refitted too). \code{jackknife} gives
standard errors and intervals from the cross-validation segment models.
\code{cv_anova} is the CV-ANOVA F test (Eriksson et al. 2008); \code{vip}
the variable importance; \code{s_plot} the S-plot coordinates of an OPLS
model; \code{diagnostics} Hotelling T2 and DModX with their limits.
}
\usage{
permutation_test(model, n = 100L, seed = 1, x = NULL, y = NULL, subject = NULL,
    groups = NULL)
\method{print}{chemo_permutation}(x, ...)
jackknife(model, what = c("coefficients", "coefficients_original", "loadings", "vip"),
    alpha = 0.05, centre = c("full", "mean"))
cv_anova(model)
vip(model)
s_plot(model, component = 1L)
diagnostics(model)
}
\arguments{
  \item{model}{A fitted model.}
  \item{n}{Number of permutations.}
  \item{seed}{Random seed (the test is reproducible for a given seed).}
  \item{x, y, subject}{Data, for a model fitted with \code{keep_data = FALSE}
    or read from JSON. For \code{print}, the test result.}
  \item{groups}{Groups to permute within (PLS, OPLS, multiblock and consensus models).}
  \item{what}{The parameter to jack-knife.}
  \item{alpha}{Level of the intervals.}
  \item{centre}{Centre of the jack-knife variance: the full model or the segment mean.}
  \item{component}{Predictive component.}
  \item{...}{Unused.}
}
\examples{
set.seed(4)
x <- matrix(rnorm(400), 40)
y <- x[, 1] + rnorm(40, sd = 0.5)
m <- opls(x, y, ortho = 1)
permutation_test(m, n = 20)
cv_anova(m)
head(jackknife(m)$se)
}
