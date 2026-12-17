\name{selectivity_ratio}
\alias{selectivity_ratio}
\alias{smc}
\title{Selectivity ratio and significance multivariate correlation}
\description{
Both split each scaled variable of the training data into a part explained
along the model's regression vector \code{b} for one response and a residual.
The selectivity ratio (target projection; Rajalahti et al. 2009) regresses
each variable on the target-projected score \eqn{t = X b / |b|}{t = X b / |b|}:
\code{sr} is explained over residual sum of squares, with a p-value from
F(N - 1, N - 2). sMC (Tran et al. 2014) takes the projection
\eqn{X b b^T / |b|^2}{X b b^T / |b|^2} as the explained part and tests
\code{f} = explained / (residual / (N - 2)) with F(1, N - 2). For OPLS the
target-projected score is the predictive score (one response).
}
\usage{
selectivity_ratio(model, response = 1L, x = NULL)
smc(model, response = 1L, x = NULL)
}
\arguments{
  \item{model}{A PLS, OPLS, multiblock PLS or consensus OPLS model.}
  \item{response}{The response, by number or name; for DA models a class
    (see \code{model$response_classes}: with two classes the response is the
    second class).}
  \item{x}{The training data (a list of blocks for multiblock models), for a
    model fitted with \code{keep_data = FALSE} or read from JSON.}
}
\value{
A data frame with one row per variable: \code{explained}, \code{residual},
\code{sr} (or \code{f}) and \code{p}; the target-projected scores in
\code{attr(, "scores")}.
}
\references{
Rajalahti T, Arneberg R, Berven FS, Myhr KM, Ulvik RJ, Kvalheim OM (2009).
Biomarker discovery in mass spectral profiles by means of selectivity ratio
plot. Chemometrics and Intelligent Laboratory Systems 95, 35-48.

Tran TN, Afanador NL, Buydens LMC, Blanchet L (2014). Interpretation of
variable importance in partial least squares with significance multivariate
correlation (sMC). Chemometrics and Intelligent Laboratory Systems 138,
153-160.
}
\examples{
set.seed(6)
x <- matrix(rnorm(300), 30)
y <- x[, 1] - x[, 2] + rnorm(30, sd = 0.5)
m <- pls(x, y, ncomp = 2)
head(selectivity_ratio(m))
head(smc(m))
}
