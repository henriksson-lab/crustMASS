\name{opls_ep}
\alias{opls_ep}
\alias{paired_differences}
\alias{within_subjects}
\title{Paired and repeated designs}
\description{
\code{opls_ep} fits OPLS-EP (effect projections, Jonsson et al. 2015): the
paired differences are fitted against a constant response without centring.
\code{paired_differences} forms \code{after - before}, from two matrices or
from one long matrix with a subject and a condition per row.
\code{within_subjects} removes each subject's mean, the matrix a multilevel
model is fitted to (Westerhuis et al. 2010).
}
\usage{
opls_ep(x, after = NULL, subject = NULL, condition = NULL, before_level = NULL,
    after_level = NULL, ortho = NULL, scaling = "uv", cv = 7,
    missing = c("rescale", "zero"), alpha = 0.05, tol = 1e-12,
    max_iter = 10000L, keep_data = TRUE)
paired_differences(x, after = NULL, subject = NULL, condition = NULL,
    before_level = NULL, after_level = NULL)
within_subjects(x, subject)
}
\arguments{
  \item{x}{Differences (with neither \code{after} nor \code{subject}), the
    \dQuote{before} matrix (with \code{after}), or a long matrix (with
    \code{subject} and \code{condition}).}
  \item{after}{The \dQuote{after} matrix, rows paired with \code{x}.}
  \item{subject, condition}{Subject and condition of each row of a long matrix.}
  \item{before_level, after_level}{The two conditions; by default the
    factor levels (or first two values) of \code{condition}.}
  \item{ortho}{Number of orthogonal components (\code{NULL}: automatic).}
  \item{scaling}{Scaling of the differences; centring is always dropped.}
  \item{cv, missing, alpha, tol, max_iter, keep_data}{As in \code{\link{opls}}.}
}
\examples{
set.seed(2)
before <- matrix(rnorm(200), 20)
after <- before + matrix(rep(c(1, 0.5, 0, 0, 0, 0, 0, 0, 0, 0), each = 20), 20) +
  matrix(rnorm(200, sd = 0.3), 20)
ep <- opls_ep(before, after, ortho = 0)
ep
}
