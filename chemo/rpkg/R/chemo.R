# User-facing functions. The R side only turns formulas, data frames and
# factors into matrices and label vectors; fitting, validation and
# prediction run in Rust.

# ---------------------------------------------------------------------------
# Input helpers

# base R has this from 4.4.0 on
`%||%` <- function(a, b) if (is.null(a)) b else a

as_x <- function(x, what = "x") {
  if (is.data.frame(x)) {
    ok <- vapply(x, function(v) is.numeric(v) || is.logical(v), logical(1))
    if (!all(ok))
      stop(what, " has non-numeric columns: ", paste(names(x)[!ok], collapse = ", "))
    x <- as.matrix(x)
  }
  if (is.null(dim(x))) x <- matrix(x, ncol = 1L)
  if (!is.numeric(x) && !is.logical(x)) stop(what, " must be numeric")
  storage.mode(x) <- "double"
  x
}

# A response: list(y = numeric matrix or NULL, labels, classes).
as_response <- function(y) {
  if (is.factor(y) || is.character(y)) {
    if (anyNA(y)) stop("class labels must not be missing")
    f <- if (is.factor(y)) droplevels(y) else factor(y)
    list(y = NULL, labels = as.character(f), classes = levels(f))
  } else {
    y <- as_x(y, "y")
    if (anyNA(y)) stop("y must not have missing values")
    list(y = y, labels = character(0), classes = character(0))
  }
}

# Cross-validation argument: NULL / 0 for none, a segment count, or one
# segment number (from 1) per observation.
as_folds <- function(cv) {
  if (is.null(cv) || identical(cv, FALSE)) return(0)
  if (is.factor(cv)) return(as.numeric(cv))
  as.numeric(cv)
}

opts_list <- function(...) {
  o <- list(...)
  o[!vapply(o, is.null, logical(1))]
}

subject_labels <- function(subject, n) {
  if (is.null(subject)) return(NULL)
  if (length(subject) != n) stop("one subject per observation is needed")
  if (anyNA(subject)) stop("subjects must not be missing")
  as.character(subject)
}

# Split `y ~ x | subject` into the formula without the bar and the subject
# expression.
split_bar <- function(formula) {
  rhs <- formula[[3L]]
  if (is.call(rhs) && identical(rhs[[1L]], as.name("|"))) {
    f <- formula
    f[[3L]] <- rhs[[2L]]
    list(formula = f, subject = rhs[[3L]])
  } else {
    list(formula = formula, subject = NULL)
  }
}

# Response and predictor matrix from a formula; `.` excludes the subject
# column.
formula_data <- function(formula, data, env) {
  s <- split_bar(formula)
  subject <- NULL
  if (!is.null(s$subject)) {
    subject <- eval(s$subject, if (missing(data)) NULL else data, env)
    if (!missing(data) && is.name(s$subject))
      data <- data[, setdiff(names(data), as.character(s$subject)), drop = FALSE]
  }
  mf <- if (missing(data)) model.frame(s$formula, na.action = na.pass)
        else model.frame(s$formula, data, na.action = na.pass)
  y <- model.response(mf)
  tt <- attr(mf, "terms")
  attr(tt, "intercept") <- 0L
  x <- model.matrix(tt, mf)
  attr(x, "assign") <- NULL
  attr(x, "contrasts") <- NULL
  list(x = x, y = y, subject = subject)
}

# A list of blocks as numeric matrices with names: unnamed blocks become
# block1, block2, ..., and columns without names <block>_1, <block>_2, ...
as_blocks <- function(blocks) {
  if (!is.list(blocks) || is.data.frame(blocks)) stop("blocks must be a list of matrices")
  blocks <- lapply(blocks, as_x, what = "block")
  bn <- names(blocks)
  if (is.null(bn)) bn <- rep("", length(blocks))
  bn[bn == ""] <- paste0("block", seq_along(blocks))[bn == ""]
  names(blocks) <- bn
  for (k in seq_along(blocks))
    if (is.null(colnames(blocks[[k]])))
      colnames(blocks[[k]]) <- paste0(bn[k], "_", seq_len(ncol(blocks[[k]])))
  blocks
}

# ---------------------------------------------------------------------------
# Model objects

component_names <- function(prefix, k) if (k > 0) paste0(prefix, seq_len(k)) else character(0)

name_rows <- function(m, rn) {
  if (is.matrix(m) && !is.null(rn) && nrow(m) == length(rn)) rownames(m) <- rn
  m
}

# Build the R object from the JSON returned by a fit.
new_model <- function(json, alpha = 0.05, xnames = NULL, ynames = NULL, obsnames = NULL,
                      call = NULL, data = NULL) {
  d <- rs_describe(json, alpha)
  d$json <- json
  d$alpha <- alpha
  d$call <- call
  d$data <- data
  d$xnames <- xnames
  d$ynames <- ynames
  d$obsnames <- obsnames
  # Dimension names.
  for (m in c("loadings", "weights", "weights_star", "coefficients", "coefficients_original",
              "ortho_loadings", "ortho_weights", "p_cov", "p_corr", "x_weights",
              "x_ortho_weights", "x_ortho_loadings"))
    d[[m]] <- name_rows(d[[m]], xnames)
  for (m in c("scores", "ortho_scores", "y_scores", "fitted", "cv_predictions", "x_scores",
              "x_ortho_scores", "y_ortho_scores"))
    d[[m]] <- name_rows(d[[m]], obsnames)
  for (v in c("vip", "vip_pred", "vip_ortho", "r2_per_variable"))
    if (!is.null(d[[v]]) && length(d[[v]]) == length(xnames)) names(d[[v]]) <- xnames
  for (v in c("t2", "dmodx"))
    if (!is.null(d[[v]]) && length(d[[v]]) == length(obsnames)) names(d[[v]]) <- obsnames
  pred_prefix <- if (d$kind %in% c("pca")) "PC" else if (!is.null(d$n_pred)) "p" else "t"
  if (is.matrix(d$scores)) colnames(d$scores) <- component_names(pred_prefix, ncol(d$scores))
  if (is.matrix(d$loadings)) colnames(d$loadings) <- component_names(pred_prefix, ncol(d$loadings))
  if (is.matrix(d$ortho_scores)) colnames(d$ortho_scores) <- component_names("o", ncol(d$ortho_scores))
  if (is.matrix(d$ortho_loadings)) colnames(d$ortho_loadings) <- component_names("o", ncol(d$ortho_loadings))
  yn <- response_names(d, ynames)
  for (m in c("coefficients", "coefficients_original", "fitted", "cv_predictions"))
    if (is.matrix(d[[m]]) && length(yn) == ncol(d[[m]])) colnames(d[[m]]) <- yn
  if (!is.null(d$intercept) && length(yn) == length(d$intercept)) names(d$intercept) <- yn
  class(d) <- c(paste0("chemo_", gsub("-", "_", d$kind)), "chemo_model")
  d
}

# Names of the response columns: for DA the class each dummy column stands
# for (with two classes, the single column is the second class).
response_names <- function(model, ynames = model$ynames) {
  if (!is.null(model$response_classes)) model$response_classes else ynames
}

# Names of the components of an OPLS model: predictive, then orthogonal.
opls_component_names <- function(model)
  c(component_names("p", model$n_pred), component_names("o", model$n_ortho))

# ---------------------------------------------------------------------------
# PCA

#' Principal component analysis (NIPALS, SIMCA-style cross-validation).
#'
#' `ncomp = NULL` selects components by cross-validation. `scaling` is one
#' of "none", "center", "pareto", "uv", "uv_uncentred", "pareto_uncentred".
pca <- function(x, ncomp = NULL, scaling = "uv", cv = 7, missing = c("rescale", "zero"),
                alpha = 0.05, tol = 1e-12, max_iter = 10000L, column_groups = 7L) {
  x <- as_x(x)
  opts <- opts_list(ncomp = ncomp, scaling = scaling, folds = as_folds(cv),
                    missing = match.arg(missing), tol = tol, max_iter = max_iter,
                    column_groups = column_groups)
  new_model(rs_pca_fit(x, opts), alpha, colnames(x), NULL, rownames(x), match.call())
}

# ---------------------------------------------------------------------------
# PLS and OPLS

supervised_opts <- function(ncomp = NULL, ortho = NULL, pred = NULL, scaling, y_scaling, cv,
                            missing, tol, max_iter) {
  opts_list(ncomp = ncomp, ortho = ortho, pred = pred, scaling = scaling,
            y_scaling = y_scaling, folds = as_folds(cv), missing = missing, tol = tol,
            max_iter = max_iter)
}

fit_supervised <- function(method, x, y, subject, opts, alpha, call, keep_data) {
  # `method` is "pls" or "opls".
  x <- as_x(x)
  r <- as_response(y)
  if (nrow(x) != if (is.null(r$y)) length(r$labels) else nrow(r$y))
    stop("x and y differ in the number of observations")
  subject <- subject_labels(subject, nrow(x))
  ynames <- if (is.null(r$y)) NULL else colnames(r$y)
  if (is.null(ynames) && !is.null(r$y)) ynames <- if (ncol(r$y) == 1) "y" else paste0("y", seq_len(ncol(r$y)))
  if (!is.null(subject)) {
    if (is.null(r$y) == FALSE) stop("multilevel models need class labels (a factor y)")
    json <- rs_multilevel_fit(method, x, r$labels, subject, opts)
  } else if (method == "pls") {
    json <- rs_pls_fit(x, r$y, r$labels, r$classes, opts)
  } else {
    json <- rs_opls_fit(x, r$y, r$labels, r$classes, opts)
  }
  data <- if (keep_data) list(x = x, y = r$y, labels = r$labels, classes = r$classes,
                              subject = subject) else NULL
  new_model(json, alpha, colnames(x), ynames, rownames(x), call, data)
}

#' PLS regression, or PLS-DA when `y` is a factor or character vector.
#'
#' A formula `y ~ . | subject` (or the `subject` argument) fits a multilevel
#' PLS-DA on the within-subject variation.
pls <- function(x, ...) UseMethod("pls")

pls.default <- function(x, y, ncomp = NULL, scaling = "uv", y_scaling = "uv", cv = 7,
                        subject = NULL, missing = c("rescale", "zero"), alpha = 0.05,
                        tol = 1e-12, max_iter = 10000L, keep_data = TRUE, ...) {
  opts <- supervised_opts(ncomp = ncomp, scaling = scaling, y_scaling = y_scaling, cv = cv,
                          missing = match.arg(missing), tol = tol, max_iter = max_iter)
  fit_supervised("pls", x, y, subject, opts, alpha, match.call(), keep_data)
}

pls.formula <- function(formula, data, ...) {
  fd <- formula_data(formula, data, environment(formula))
  m <- pls.default(fd$x, fd$y, subject = fd$subject, ...)
  m$call <- match.call()
  m
}

#' OPLS, or OPLS-DA when `y` is a factor or character vector (several
#' classes give several predictive components).
#'
#' `ortho = NULL` selects the number of orthogonal components by
#' cross-validation as R ropls does. A formula `y ~ . | subject` (or the
#' `subject` argument) fits a multilevel OPLS-DA.
opls <- function(x, ...) UseMethod("opls")

opls.default <- function(x, y, ortho = NULL, pred = NULL, scaling = "uv", y_scaling = "uv",
                         cv = 7, subject = NULL, missing = c("rescale", "zero"), alpha = 0.05,
                         tol = 1e-12, max_iter = 10000L, keep_data = TRUE, ...) {
  opts <- supervised_opts(ortho = ortho, pred = pred, scaling = scaling, y_scaling = y_scaling,
                          cv = cv, missing = match.arg(missing), tol = tol, max_iter = max_iter)
  fit_supervised("opls", x, y, subject, opts, alpha, match.call(), keep_data)
}

opls.formula <- function(formula, data, ...) {
  fd <- formula_data(formula, data, environment(formula))
  m <- opls.default(fd$x, fd$y, subject = fd$subject, ...)
  m$call <- match.call()
  m
}

# ---------------------------------------------------------------------------
# Paired designs

#' Paired differences `after - before`.
#'
#' Either two matrices with one row per pair, or one matrix with a subject
#' and a condition per row and the two condition levels `before`, `after`.
paired_differences <- function(x, after = NULL, subject = NULL, condition = NULL,
                               before_level = NULL, after_level = NULL) {
  x <- as_x(x)
  if (!is.null(after)) {
    after <- as_x(after, "after")
    if (!identical(dim(x), dim(after))) stop("before and after must have the same shape")
    d <- after - x
    return(d)
  }
  if (is.null(subject) || is.null(condition)) stop("give `after`, or `subject` and `condition`")
  if (is.null(before_level) || is.null(after_level)) {
    lv <- if (is.factor(condition)) levels(condition) else unique(as.character(condition))
    if (length(lv) != 2) stop("give before_level and after_level")
    before_level <- lv[1]
    after_level <- lv[2]
  }
  r <- rs_paired_differences_by(x, subject_labels(subject, nrow(x)), as.character(condition),
                                before_level, after_level)
  d <- r$diff
  rownames(d) <- r$subjects
  colnames(d) <- colnames(x)
  d
}

#' OPLS-EP (effect projections) for paired designs: the paired differences
#' are fitted against a constant response without centring.
#'
#' `x` is the matrix of differences, or the "before" matrix with `after`, or
#' a long matrix with `subject` and `condition` (see [paired_differences()]).
#' The default scaling divides each variable by its standard deviation
#' without centring.
opls_ep <- function(x, after = NULL, subject = NULL, condition = NULL, before_level = NULL,
                    after_level = NULL, ortho = NULL, scaling = "uv", cv = 7,
                    missing = c("rescale", "zero"), alpha = 0.05, tol = 1e-12,
                    max_iter = 10000L, keep_data = TRUE) {
  d <- if (is.null(after) && is.null(subject)) as_x(x)
       else paired_differences(x, after, subject, condition, before_level, after_level)
  opts <- supervised_opts(ortho = ortho, scaling = scaling, y_scaling = "none", cv = cv,
                          missing = match.arg(missing), tol = tol, max_iter = max_iter)
  new_model(rs_opls_ep_fit(d, opts), alpha, colnames(d), "effect", rownames(d),
            match.call(), if (keep_data) list(x = d) else NULL)
}

#' The within-subject matrix: each subject's mean removed from its rows.
within_subjects <- function(x, subject) {
  x <- as_x(x)
  w <- rs_within_subjects(x, subject_labels(subject, nrow(x)))
  dimnames(w) <- dimnames(x)
  w
}

# ---------------------------------------------------------------------------
# O2PLS and multiblock PLS

#' O2PLS between two data matrices.
o2pls <- function(x, y, joint = 1L, x_ortho = 0L, y_ortho = 0L, scaling = "center",
                  y_scaling = "center", cv = 7, algorithm = c("simultaneous", "sequential")) {
  x <- as_x(x)
  y <- as_x(y, "y")
  opts <- opts_list(joint = joint, x_ortho = x_ortho, y_ortho = y_ortho, scaling = scaling,
                    y_scaling = y_scaling, folds = as_folds(cv),
                    algorithm = match.arg(algorithm))
  m <- new_model(rs_o2pls_fit(x, y, opts), 0.05, colnames(x), colnames(y), rownames(x),
                 match.call())
  m$y_names <- colnames(y)
  m
}

#' Multiblock PLS: PLS of block-scaled, concatenated blocks (a list of
#' matrices with the same rows), with block weights, scores and importance.
mbpls <- function(blocks, y, ncomp = NULL, scaling = "uv", y_scaling = "uv", cv = 7,
                  weight = c("sqrt_variables", "total_variance", "none"), alpha = 0.05,
                  tol = 1e-12, max_iter = 10000L, keep_data = TRUE) {
  blocks <- as_blocks(blocks)
  widths <- vapply(blocks, ncol, integer(1))
  x <- do.call(cbind, blocks)
  y <- as_x(y, "y")
  opts <- supervised_opts(ncomp = ncomp, scaling = scaling, y_scaling = y_scaling, cv = cv,
                          missing = "rescale", tol = tol, max_iter = max_iter)
  m <- new_model(rs_mbpls_fit(x, as.integer(widths), y, match.arg(weight), opts), alpha,
                 colnames(x), colnames(y), rownames(x), match.call(),
                 if (keep_data) list(x = x, y = y) else NULL)
  m$block_names <- names(blocks)
  if (!is.null(names(blocks))) names(m$block_importance) <- names(blocks)
  m
}

#' Consensus OPLS, or consensus OPLS-DA when `y` is a factor (Boccard and
#' Rutledge 2013): each block (a list of matrices with the same rows) gives
#' a linear kernel normalised to unit Frobenius norm, the kernels are
#' summed with block weights, and OPLS is fitted to the sum.
#'
#' `weight`: "rv" (the RV coefficient of each block with the response),
#' "equal", or one positive number per block. `kernel_offset = 1`
#' normalises the kernel `X X' + 1` as R ConsensusOPLS does. The result
#' holds `rv`, `block_weights`, the block contributions `lambda` and their
#' normalised form `contribution` (blocks x components) and
#' `block_loadings`. Predict with a list of blocks.
consensus_opls <- function(blocks, y, ortho = NULL, pred = NULL, scaling = "uv",
                           y_scaling = "uv", cv = 7, weight = "rv", kernel_offset = 0,
                           alpha = 0.05, tol = 1e-12, max_iter = 10000L, keep_data = TRUE) {
  blocks <- as_blocks(blocks)
  widths <- vapply(blocks, ncol, integer(1))
  x <- do.call(cbind, blocks)
  r <- as_response(y)
  if (nrow(x) != if (is.null(r$y)) length(r$labels) else nrow(r$y))
    stop("blocks and y differ in the number of observations")
  if (is.numeric(weight) && length(weight) != length(blocks))
    stop("give one weight per block")
  opts <- supervised_opts(ortho = ortho, pred = pred, scaling = scaling, y_scaling = y_scaling,
                          cv = cv, missing = "rescale", tol = tol, max_iter = max_iter)
  opts$weight <- if (is.numeric(weight)) as.double(weight) else match.arg(weight, c("rv", "equal"))
  opts$kernel_offset <- as.double(kernel_offset)
  ynames <- if (is.null(r$y)) NULL else colnames(r$y) %||%
    (if (ncol(r$y) == 1) "y" else paste0("y", seq_len(ncol(r$y))))
  json <- rs_consensus_fit(x, as.integer(widths), r$y, r$labels, r$classes, opts)
  m <- new_model(json, alpha, colnames(x), ynames, rownames(x), match.call(),
                 if (keep_data) list(x = x, y = r$y, labels = r$labels) else NULL)
  bn <- names(blocks)
  cn <- opls_component_names(m)
  m$block_names <- bn
  names(m$rv) <- bn
  names(m$block_weights) <- bn
  names(m$kernel_norms) <- bn
  dimnames(m$lambda) <- list(bn, cn)
  dimnames(m$contribution) <- list(bn, cn)
  names(m$block_loadings) <- bn
  for (k in seq_along(blocks))
    dimnames(m$block_loadings[[k]]) <- list(colnames(blocks[[k]]), cn)
  m
}

# ---------------------------------------------------------------------------
# Validation

#' Permutation test: refits the model on permuted responses (within
#' subjects for multilevel models, sign flips for OPLS-EP) and reports
#' R2Y and Q2 against their permutation distributions.
#'
#' Needs the data, kept by default in the model; give `x` and `y` (and
#' `subject`) for a model fitted with `keep_data = FALSE` or loaded from
#' JSON.
permutation_test <- function(model, n = 100L, seed = 1, x = NULL, y = NULL, subject = NULL,
                             groups = NULL) {
  kind <- model$kind
  if (!kind %in% c("pls", "plsda", "opls", "oplsda", "ep", "multilevel-plsda",
                   "multilevel-oplsda", "mbpls", "consensus", "consensusda"))
    stop("permutation tests are available for PLS, OPLS, OPLS-EP, multiblock PLS and ",
         "consensus OPLS models")
  dat <- model$data
  if (!is.null(x)) {
    if (is.list(x) && !is.data.frame(x)) x <- do.call(cbind, lapply(x, as_x, what = "block"))
    dat <- list(x = as_x(x), subject = subject)
    if (!is.null(y)) {
      r <- as_response(y)
      dat$y <- r$y
      dat$labels <- r$labels
    }
  }
  if (is.null(dat$x)) stop("the model keeps no data: give x (and y)")
  n <- as.integer(n)
  r <- if (kind == "ep") {
    rs_ep_permutation_test(model$json, dat$x, n, seed)
  } else if (grepl("^multilevel", kind)) {
    if (is.null(dat$subject)) stop("give subject")
    rs_multilevel_permutation_test(model$json, dat$x, dat$labels,
                                   subject_labels(dat$subject, nrow(dat$x)), n, seed)
  } else {
    da <- !is.null(model$classes)
    if (da && length(dat$labels) == 0) stop("give the class labels as y")
    if (!da && is.null(dat$y)) stop("give y")
    g <- if (is.null(groups)) integer(0) else as.integer(factor(groups))
    rs_permutation_test(model$json, dat$x, if (da) NULL else dat$y,
                        if (da) dat$labels else character(0), g, n, seed)
  }
  class(r) <- "chemo_permutation"
  r
}

print.chemo_permutation <- function(x, ...) {
  cat(sprintf("Permutation test, %d permutations\n", length(x$perm_q2)))
  cat(sprintf("  R2Y = %.3f  p = %.3g  intercept %.3f\n", x$r2y, x$p_r2y, x$intercept_r2y))
  cat(sprintf("  Q2  = %.3f  p = %.3g  intercept %.3f\n", x$q2, x$p_q2, x$intercept_q2))
  invisible(x)
}

#' CV-ANOVA (Eriksson, Trygg and Wold 2008) of a cross-validated model, one
#' row per response.
cv_anova <- function(model) {
  a <- model$cv_anova
  if (is.null(a)) stop("no CV-ANOVA: the model was not cross-validated")
  df <- as.data.frame(a)
  yn <- response_names(model)
  if (length(yn) == nrow(df)) rownames(df) <- yn
  df
}

#' Jack-knife standard errors and confidence intervals from the
#' cross-validation segment models.
#'
#' `what`: "coefficients" (scaled), "coefficients_original", "loadings" or
#' "vip". `centre`: "full" (the full model, Martens and Martens 2000) or
#' "mean" (Tukey).
jackknife <- function(model, what = c("coefficients", "coefficients_original", "loadings", "vip"),
                      alpha = 0.05, centre = c("full", "mean")) {
  what <- match.arg(what)
  j <- rs_jackknife(model$json, what, match.arg(centre), alpha)
  for (m in c("estimate", "se", "lower", "upper", "excludes_zero")) {
    j[[m]] <- name_rows(j[[m]], model$xnames)
    if (what %in% c("coefficients", "coefficients_original")) {
      yn <- response_names(model)
      if (length(yn) == ncol(j[[m]])) colnames(j[[m]]) <- yn
    }
  }
  j$excludes_zero <- j$excludes_zero != 0
  j
}

#' Variable importance in projection.
vip <- function(model) {
  if (!is.null(model$vip_pred)) {
    data.frame(vip_pred = model$vip_pred, vip_ortho = model$vip_ortho,
               row.names = model$xnames)
  } else if (!is.null(model$vip)) {
    model$vip
  } else stop("the model has no VIP")
}

# Selectivity ratio or sMC table.
importance_table <- function(model, kind, response, x) {
  if (is.null(x)) {
    x <- model$data$x
    if (is.null(x)) stop("the model keeps no data: give the training x")
  } else if (is.list(x) && !is.data.frame(x)) {
    x <- do.call(cbind, lapply(x, as_x, what = "block"))
  }
  x <- as_x(x)
  if (is.character(response)) {
    k <- match(response, response_names(model))
    if (is.na(k)) stop("unknown response ", response)
    response <- k
  }
  r <- rs_importance(model$json, x, as.integer(response), kind)
  stat <- if (kind == "sr") "sr" else "f"
  d <- data.frame(explained = r$explained, residual = r$residual, r$statistic, p = r$p_value)
  if (length(model$xnames) == nrow(d) && !anyDuplicated(model$xnames)) rownames(d) <- model$xnames
  names(d)[3] <- stat
  attr(d, "scores") <- name_rows(as.matrix(r$scores), model$obsnames)[, 1]
  class(d) <- c("chemo_importance", "data.frame")
  d
}

#' Selectivity ratio (target projection; Rajalahti et al. 2009) of each
#' variable for one response of a PLS or OPLS model (by number or name; for
#' DA models the class, see `model$response_classes`): explained and
#' residual sums of squares of each scaled variable on the target-projected
#' score, their ratio `sr`, and its p-value from F(N - 1, N - 2). The
#' target-projected scores are in `attr(, "scores")`. Needs the training
#' data, kept by default in the model.
selectivity_ratio <- function(model, response = 1L, x = NULL)
  importance_table(model, "sr", response, x)

#' Significance multivariate correlation (sMC; Tran et al. 2014): each
#' variable's variation along the regression vector against the residual,
#' with an F(1, N - 2) test. Arguments as [selectivity_ratio()].
smc <- function(model, response = 1L, x = NULL) importance_table(model, "smc", response, x)

#' S-plot values of an OPLS model: covariance p(cov) and correlation p(corr)
#' of the predictive scores with each scaled variable.
s_plot <- function(model, component = 1L) {
  if (is.null(model$p_corr)) stop("S-plot values need an OPLS model")
  data.frame(p_cov = model$p_cov[, component], p_corr = model$p_corr[, component],
             row.names = model$xnames)
}

#' Hotelling T2 and DModX with their limits at level `alpha` (set at fit).
diagnostics <- function(model) {
  if (is.null(model$t2)) stop("the model has no diagnostics")
  data.frame(t2 = model$t2, dmodx = model$dmodx, row.names = model$obsnames) -> d
  attr(d, "t2_limit") <- model$t2_limit
  attr(d, "dmodx_limit") <- model$dmodx_limit
  d
}

# ---------------------------------------------------------------------------
# Saving

#' The model as a JSON string, readable by [model_from_json()] and by Rust
#' programs using massrust-chemo with the serde feature. Data kept for
#' permutation tests is not included.
model_to_json <- function(model) {
  attr_names <- list(xnames = model$xnames, ynames = model$ynames, obsnames = model$obsnames)
  structure(model$json, names_json = attr_names)
}

model_from_json <- function(json, alpha = 0.05, xnames = NULL, ynames = NULL, obsnames = NULL) {
  a <- attr(json, "names_json")
  if (is.null(xnames)) xnames <- a$xnames
  if (is.null(ynames)) ynames <- a$ynames
  if (is.null(obsnames)) obsnames <- a$obsnames
  new_model(as.character(json), alpha, xnames, ynames, obsnames)
}

# ---------------------------------------------------------------------------
# Methods

#' Scores of a model.
scores <- function(object, ...) UseMethod("scores")

scores.chemo_model <- function(object, ortho = FALSE, ...) {
  if (ortho) object$ortho_scores else if (!is.null(object$scores)) object$scores else object$x_scores
}

coef.chemo_model <- function(object, original = TRUE, ...) {
  if (original) {
    if (is.null(object$coefficients_original)) stop("the model has no coefficients")
    rbind("(Intercept)" = object$intercept, object$coefficients_original)
  } else object$coefficients
}

fitted.chemo_model <- function(object, ...) object$fitted

#' Predictions for new data with the same columns as at fit.
#'
#' `type`: "response" (Y), "class" (DA models), "scores", or "all" for a
#' list with scores, T2 and DModX. Multilevel models need `subject` for the
#' new data, whose within-subject matrix is predicted; multiblock models take
#' a list of blocks.
predict.chemo_model <- function(object, newdata, type = c("response", "class", "scores", "all"),
                                subject = NULL, ...) {
  type <- match.arg(type)
  if (missing(newdata)) {
    return(switch(type, response = object$fitted, scores = object$scores,
                  class = { cl <- object$classes; if (is.null(cl)) stop("not a DA model")
                            cl[max.col(object$fitted, ties.method = "first")] },
                  all = list(y = object$fitted, scores = object$scores, t2 = object$t2,
                             dmodx = object$dmodx)))
  }
  if (inherits(object, c("chemo_mbpls", "chemo_consensus", "chemo_consensusda"))) {
    if (is.list(newdata) && !is.data.frame(newdata))
      newdata <- do.call(cbind, lapply(newdata, as_x, what = "block"))
  }
  x <- as_x(newdata, "newdata")
  if (!is.null(object$xnames) && ncol(x) != length(object$xnames))
    stop(sprintf("newdata has %d columns, the model %d", ncol(x), length(object$xnames)))
  if (grepl("^multilevel", object$kind)) {
    if (is.null(subject)) stop("give the subject of each new observation")
    x <- rs_within_subjects(x, subject_labels(subject, nrow(x)))
  }
  r <- rs_predict(object$json, x)
  rn <- rownames(newdata)
  for (m in c("y", "scores", "ortho_scores")) r[[m]] <- name_rows(r[[m]], rn)
  yn <- response_names(object)
  if (is.matrix(r$y) && length(yn) == ncol(r$y)) colnames(r$y) <- yn
  if (is.matrix(r$scores) && is.matrix(object$scores)) colnames(r$scores) <- colnames(object$scores)
  switch(type,
         response = r$y,
         class = { if (is.null(r$class)) stop("not a DA model"); r$class },
         scores = r$scores,
         all = r)
}

model_title <- function(kind) {
  switch(kind, pca = "PCA", pls = "PLS", plsda = "PLS-DA", opls = "OPLS", oplsda = "OPLS-DA",
         ep = "OPLS-EP", "multilevel-plsda" = "Multilevel PLS-DA",
         "multilevel-oplsda" = "Multilevel OPLS-DA", o2pls = "O2PLS", mbpls = "Multiblock PLS",
         consensus = "Consensus OPLS", consensusda = "Consensus OPLS-DA",
         kind)
}

fmt <- function(v) if (is.null(v) || length(v) == 0) "-" else paste(sprintf("%.3f", v), collapse = " ")

print.chemo_model <- function(x, ...) {
  n <- length(x$obsnames %||% x$t2)
  cat(model_title(x$kind), "model\n")
  if (!is.null(x$xnames)) cat(sprintf("  %d observations, %d variables\n", nrow(x$scores %||% x$x_scores), length(x$xnames)))
  k <- x$kind
  if (k == "pca") {
    cat(sprintf("  %d components   R2X(cum) %s   Q2(cum) %s\n", ncol(x$scores),
                fmt(utils::tail(x$r2x_cum, 1)), fmt(utils::tail(x$q2_cum, 1))))
  } else if (!is.null(x$n_ortho)) {
    cat(sprintf("  %d predictive + %d orthogonal   R2X(cum) %s   R2Y(cum) %s   Q2(cum) %s\n",
                x$n_pred, x$n_ortho, fmt(x$r2x_total), fmt(x$r2y), fmt(x$q2)))
  } else if (!is.null(x$r2y_cum)) {
    cat(sprintf("  %d components   R2X(cum) %s   R2Y(cum) %s   Q2(cum) %s\n", ncol(x$scores),
                fmt(utils::tail(x$r2x_cum, 1)), fmt(utils::tail(x$r2y_cum, 1)),
                fmt(utils::tail(x$q2_cum, 1))))
  } else if (k == "o2pls") {
    cat(sprintf("  R2X %s  R2Y %s  Q2X %s  Q2Y %s\n", fmt(x$r2x), fmt(x$r2y), fmt(x$q2x), fmt(x$q2y)))
  }
  if (!is.null(x$classes)) cat("  classes:", paste(x$classes, collapse = ", "), "\n")
  if (!is.null(x$subjects)) cat(sprintf("  %d subjects\n", length(x$subjects)))
  if (!is.null(x$contribution)) {
    cat("  block contributions (predictive):\n")
    print(round(x$contribution[, seq_len(x$n_pred), drop = FALSE], 3))
  }
  invisible(x)
}

summary.chemo_model <- function(object, ...) {
  print(object)
  if (!is.null(object$cv_anova)) {
    cat("\nCV-ANOVA\n")
    print(cv_anova(object))
  }
  if (!is.null(object$rmsee)) cat("\nRMSEE", fmt(object$rmsee), "  RMSECV", fmt(object$rmsecv), "\n")
  invisible(object)
}

`%||%` <- function(a, b) if (is.null(a)) b else a
