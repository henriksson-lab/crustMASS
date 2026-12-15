\name{pca}
\alias{pca}
\title{Principal component analysis}
\description{NIPALS PCA with SIMCA-style cross-validation; missing values allowed.}
\usage{
pca(x, ncomp = NULL, scaling = "uv", cv = 7, missing = c("rescale", "zero"),
    alpha = 0.05, tol = 1e-12, max_iter = 10000L, column_groups = 7L)
}
\arguments{
  \item{x}{Numeric matrix or data frame, observations in rows.}
  \item{ncomp}{Number of components; \code{NULL} selects them by cross-validation.}
  \item{scaling}{Column scaling (see \code{\link{chemo-package}}).}
  \item{cv}{Cross-validation segments (see \code{\link{chemo-package}}).}
  \item{missing}{Scores of rows with missing values: rescaled projection
    (\code{"rescale"}) or missing entries as zero (\code{"zero"}, as ropls).}
  \item{alpha}{Level of the Hotelling T2 and DModX limits.}
  \item{tol, max_iter}{NIPALS convergence tolerance and iteration limit.}
  \item{column_groups}{Variable groups left out together when predicting
    held-out elements in cross-validation.}
}
\value{An object of class \code{chemo_pca} with \code{scores},
  \code{loadings}, \code{variance}, \code{r2x}, \code{r2x_cum}, \code{q2},
  \code{q2_cum}, \code{t2}, \code{dmodx} and their limits.}
\examples{
m <- pca(USArrests, ncomp = 2)
m
head(scores(m))
}
