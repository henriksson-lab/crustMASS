\name{model_to_json}
\alias{model_to_json}
\alias{model_from_json}
\title{Save and restore models as JSON}
\description{
The JSON string holds the complete Rust model (and the response it was
fitted to), readable by \code{model_from_json} and by Rust programs using
massrust-chemo with the serde feature. Data kept for permutation tests is
not included. Models also survive \code{saveRDS}.
}
\usage{
model_to_json(model)
model_from_json(json, alpha = 0.05, xnames = NULL, ynames = NULL, obsnames = NULL)
}
\arguments{
  \item{model}{A fitted model.}
  \item{json}{A string from \code{model_to_json} (names are restored from
    its attribute, if present).}
  \item{alpha}{Level of the T2 and DModX limits.}
  \item{xnames, ynames, obsnames}{Variable, response and observation names.}
}
\examples{
m <- pca(USArrests, ncomp = 2)
j <- model_to_json(m)
m2 <- model_from_json(j)
all.equal(scores(m), scores(m2))
}
