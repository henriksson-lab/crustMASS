\name{plot.chemo_model}
\alias{plot.chemo_model}
\alias{plot.chemo_permutation}
\alias{plot.chemo_importance}
\title{Plots of models, permutation tests and variable importance}
\description{
Base-graphics plots of a fitted model. \code{"overview"} draws four panels:
the summary, the scores, the S-plot (OPLS) or loadings, and the outlier plot.
}
\usage{
\method{plot}{chemo_model}(x, type = "overview", comp = NULL, group = NULL,
    labels = NULL, response = 1L, top = 30L, alpha = x$alpha \%||\% 0.05, ...)
\method{plot}{chemo_permutation}(x, ...)
\method{plot}{chemo_importance}(x, top = 30L, alpha = 0.05, ...)
}
\arguments{
  \item{x}{A model, a \code{\link{permutation_test}} result, or the result
    of \code{\link{selectivity_ratio}} or \code{\link{smc}}.}
  \item{type}{\code{"overview"}, \code{"scores"} (with the Hotelling T2
    ellipse at level \code{1 - alpha}), \code{"loadings"}, \code{"splot"}
    (OPLS), \code{"vip"}, \code{"summary"} (R2X, R2Y and Q2),
    \code{"diagnostics"} (T2 against DModX with their limits),
    \code{"predicted"} (observed against fitted and cross-validated
    responses; needs the kept data), \code{"coefficients"} or
    \code{"contribution"} (block contributions of consensus and multiblock
    models).}
  \item{comp}{One or two components (for OPLS numbered predictive, then
    orthogonal). The default is the first two predictive components, else
    the predictive and first orthogonal component; one component is plotted
    against the observation index.}
  \item{group}{Colouring of observations: a factor or a numeric vector. By
    default the classes of a DA model or the response kept with the model.}
  \item{labels}{\code{TRUE} or \code{FALSE} to label all or no points, or a
    selection. By default few points are all labelled, otherwise those outside
    the limits.}
  \item{response}{Response for \code{"predicted"} and \code{"coefficients"}.}
  \item{top}{Number of variables in bar plots.}
  \item{alpha}{Level of limits and of the significance colouring.}
  \item{...}{Passed to the underlying graphics function.}
}
\examples{
set.seed(7)
x <- matrix(rnorm(400), 40)
cls <- factor(rep(c("a", "b"), 20))
x[cls == "b", 1:3] <- x[cls == "b", 1:3] + 1.5
m <- opls(x, cls, ortho = 1)
plot(m)
plot(m, "scores", labels = FALSE)
plot(permutation_test(m, n = 20))
plot(selectivity_ratio(m))
}
