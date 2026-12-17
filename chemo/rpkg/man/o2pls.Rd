\name{o2pls}
\alias{o2pls}
\alias{mbpls}
\title{O2PLS and multiblock PLS}
\description{
\code{o2pls} models the joint and the specific variation of two data
matrices. \code{mbpls} fits PLS to block-scaled, concatenated blocks and
reports block weights, scores, explained variance and importance.
}
\usage{
o2pls(x, y, joint = 1L, x_ortho = 0L, y_ortho = 0L, scaling = "center",
    y_scaling = "center", cv = 7, algorithm = c("simultaneous", "sequential"))
mbpls(blocks, y, ncomp = NULL, scaling = "uv", y_scaling = "uv", cv = 7,
    weight = c("sqrt_variables", "total_variance", "none"), alpha = 0.05,
    tol = 1e-12, max_iter = 10000L, keep_data = TRUE)
}
\arguments{
  \item{x, y}{Numeric matrices with the same rows.}
  \item{joint, x_ortho, y_ortho}{Numbers of joint and specific components.}
  \item{scaling, y_scaling}{Column scaling.}
  \item{cv}{Cross-validation segments (for Q2).}
  \item{algorithm}{O2PLS algorithm.}
  \item{blocks}{A (named) list of matrices with the same rows.}
  \item{ncomp}{Number of components; \code{NULL} selects them by cross-validation.}
  \item{weight}{Block weighting after column scaling.}
  \item{alpha, tol, max_iter, keep_data}{As in \code{\link{pls}}.}
}
\examples{
set.seed(3)
t <- rnorm(30)
x <- outer(t, rnorm(8)) + matrix(rnorm(240, sd = 0.3), 30)
y <- outer(t, rnorm(3)) + matrix(rnorm(90, sd = 0.3), 30)
o2pls(x, y, joint = 1)
mbpls(list(a = x[, 1:4], b = x[, 5:8]), y[, 1], ncomp = 1)
}
