\name{predict.chemo_model}
\alias{predict.chemo_model}
\alias{coef.chemo_model}
\alias{fitted.chemo_model}
\alias{scores}
\alias{scores.chemo_model}
\alias{print.chemo_model}
\alias{summary.chemo_model}
\title{Methods for fitted models}
\description{Prediction, coefficients, fitted values, scores and printing.}
\usage{
\method{predict}{chemo_model}(object, newdata, type = c("response", "class", "scores", "all"),
    subject = NULL, ...)
\method{coef}{chemo_model}(object, original = TRUE, ...)
\method{fitted}{chemo_model}(object, ...)
scores(object, ...)
\method{scores}{chemo_model}(object, ortho = FALSE, ...)
\method{print}{chemo_model}(x, ...)
\method{summary}{chemo_model}(object, ...)
}
\arguments{
  \item{object, x}{A fitted model.}
  \item{newdata}{New observations with the columns used at fit (a list of
    blocks for multiblock models).}
  \item{type}{Responses, classes (DA models), scores, or a list with scores,
    T2 and DModX.}
  \item{subject}{Subjects of the new observations, for multilevel models.}
  \item{original}{Coefficients for unscaled data with an intercept row
    (\code{TRUE}) or for scaled data.}
  \item{ortho}{Orthogonal instead of predictive scores (OPLS).}
  \item{...}{Unused.}
}
