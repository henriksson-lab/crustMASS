\name{consensus_opls}
\alias{consensus_opls}
\title{Consensus OPLS and OPLS-DA for multiblock data}
\description{
Consensus OPLS (Boccard and Rutledge 2013): each block is column-scaled and
gives a linear kernel \eqn{X_k X_k^T}{X_k X_k^T}, normalised to unit Frobenius
norm; the normalised kernels are summed with block weights and OPLS is fitted
to the sum (as OPLS of the concatenated blocks, each multiplied by
\eqn{\sqrt{w_k / |K_k|_F}}{sqrt(w_k / |K_k|)}). A factor \code{y} gives
consensus OPLS-DA.
}
\usage{
consensus_opls(blocks, y, ortho = NULL, pred = NULL, scaling = "uv",
    y_scaling = "uv", cv = 7, weight = "rv", kernel_offset = 0, alpha = 0.05,
    tol = 1e-12, max_iter = 10000L, keep_data = TRUE)
}
\arguments{
  \item{blocks}{A (named) list of numeric matrices with the same rows and no
    missing values.}
  \item{y}{Numeric response(s), or a factor for consensus OPLS-DA.}
  \item{ortho, pred, scaling, y_scaling, cv, alpha, tol, max_iter, keep_data}{As
    in \code{\link{opls}}; \code{scaling} is applied to each block's columns.}
  \item{weight}{Block weights: \code{"rv"} (the RV coefficient of each block's
    kernel with that of the centred, scaled response), \code{"equal"}, or one
    positive number per block.}
  \item{kernel_offset}{Constant \code{c} of the kernel \code{X X^T + c} whose
    norm normalises a block: 0 for the linear kernel, 1 as the R package
    ConsensusOPLS (whose block weights are not the RV coefficients above;
    give them as numbers to reproduce its models).}
}
\value{
A model as \code{\link{opls}} returns, with in addition \code{rv},
\code{block_weights}, \code{kernel_norms}, the block contributions
\code{lambda} (\eqn{t^T K_k t / (|K_k|_F\, t^T t)}{t^T K_k t / (|K_k| t^T t)}; blocks
by components, predictive first), \code{contribution} (\code{lambda}
normalised to sum to one over blocks) and \code{block_loadings}
(\eqn{X_k^T t / t^T t}{X_k^T t / t^T t} per block). \code{predict},
\code{permutation_test}, \code{selectivity_ratio} and \code{smc} take the
blocks as a list.
}
\references{
Boccard J, Rutledge DN (2013). A consensus orthogonal partial least squares
discriminant analysis (OPLS-DA) strategy for multiblock Omics data fusion.
Analytica Chimica Acta 769, 30-39.
}
\examples{
set.seed(5)
cls <- factor(rep(c("ctrl", "case"), each = 15))
shift <- ifelse(cls == "case", 1.5, 0)
blocks <- list(lc = matrix(rnorm(30 * 20), 30) + shift,
               nmr = matrix(rnorm(30 * 8), 30))
m <- consensus_opls(blocks, cls, ortho = 1)
m$contribution
table(predict(m, blocks, type = "class"), cls)
}
