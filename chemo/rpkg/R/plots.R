# Plots in base graphics. Everything drawn is a number the model already
# holds (computed in Rust); the code here only lays it out.

plot_types <- c("overview", "scores", "loadings", "splot", "vip", "summary", "diagnostics",
                "predicted", "coefficients", "contribution")

#' Plots of a fitted model.
#'
#' `type`: "overview" (four panels), "scores" (with the Hotelling T2
#' ellipse), "loadings", "splot" (OPLS), "vip", "summary" (R2 and Q2 per
#' component), "diagnostics" (T2 against DModX with their limits),
#' "predicted" (observed against fitted and cross-validated responses),
#' "coefficients" or "contribution" (block contributions of consensus and
#' multiblock models).
plot.chemo_model <- function(x, type = "overview", comp = NULL, group = NULL, labels = NULL,
                             response = 1L, top = 30L, alpha = x$alpha %||% 0.05, ...) {
  type <- match.arg(type, plot_types)
  switch(type,
         overview = plot_overview(x, comp, group, labels, alpha),
         scores = plot_scores(x, comp, group, labels, alpha, ...),
         loadings = plot_loadings(x, comp, labels, ...),
         splot = plot_splot(x, labels, ...),
         vip = plot_vip(x, top, ...),
         summary = plot_summary(x, ...),
         diagnostics = plot_diagnostics(x, labels, ...),
         predicted = plot_predicted(x, response, labels, ...),
         coefficients = plot_coefficients(x, response, top, ...),
         contribution = plot_contribution(x, ...))
  invisible(x)
}

plot_overview <- function(x, comp, group, labels, alpha) {
  op <- graphics::par(mfrow = c(2, 2), mar = c(4.2, 4.2, 2.5, 1))
  on.exit(graphics::par(op))
  plot_summary(x)
  plot_scores(x, comp, group, labels, alpha)
  if (!is.null(x$p_corr)) plot_splot(x, labels) else plot_loadings(x, comp, labels)
  if (!is.null(x$t2)) plot_diagnostics(x, labels) else plot_vip(x, 30L)
}

# ---------------------------------------------------------------------------
# Helpers

has_ortho <- function(x) !is.null(x$n_ortho)

# Scores of all components (predictive, then orthogonal) with axis labels.
all_scores <- function(x) {
  if (has_ortho(x)) {
    s <- cbind(x$scores, x$ortho_scores)
    r2 <- c(x$r2x_pred, x$r2x_ortho)
  } else if (!is.null(x$scores)) {
    s <- x$scores
    r2 <- x$r2x
  } else stop("this model has no scores to plot")
  colnames(s) <- if (has_ortho(x)) opls_component_names(x) else colnames(x$scores)
  list(m = s, r2 = r2)
}

all_loadings <- function(x) {
  if (has_ortho(x)) {
    l <- cbind(x$loadings, x$ortho_loadings)
    colnames(l) <- opls_component_names(x)
    l
  } else if (!is.null(x$loadings)) x$loadings else stop("this model has no loadings to plot")
}

# Default components: the first two predictive ones (several classes or
# responses), else the predictive and first orthogonal of OPLS, else a
# single component against the observation index.
default_comp <- function(x, k) {
  n_pred <- if (has_ortho(x)) x$n_pred else k
  if (n_pred >= 2) c(1L, 2L)
  else if (has_ortho(x) && x$n_ortho > 0) c(1L, x$n_pred + 1L)
  else 1L
}

check_comp <- function(comp, k) {
  comp <- as.integer(comp)
  if (!length(comp) %in% 1:2 || any(comp < 1 | comp > k))
    stop(sprintf("comp must be one or two components in 1..%d", k))
  comp
}

axis_label <- function(name, r2) if (length(r2) && is.finite(r2)) sprintf("%s (%.1f%%)", name, 100 * r2) else name

# Groups for colouring: given, else the class labels or the response kept
# with the model.
plot_groups <- function(x, group) {
  if (!is.null(group)) return(group)
  d <- x$data
  if (!is.null(d$labels) && length(d$labels)) factor(d$labels, levels = x$classes %||% unique(d$labels))
  else if (!is.null(d$y) && ncol(d$y) == 1) d$y[, 1]
  else NULL
}

# Colours per observation and a legend function.
group_colours <- function(g, n) {
  if (is.null(g)) return(list(col = rep("grey20", n), legend = function() NULL))
  if (length(g) != n) stop("one group per observation is needed")
  if (is.numeric(g)) {
    pal <- grDevices::hcl.colors(64, "Viridis")
    r <- range(g, finite = TRUE)
    k <- if (diff(r) > 0) 1 + round(63 * (g - r[1]) / diff(r)) else rep(32, n)
    list(col = pal[k], legend = function()
      graphics::legend("topright", legend = signif(c(r[2], mean(r), r[1]), 3),
                       col = pal[c(64, 32, 1)], pch = 19, bg = legend_bg(), box.col = NA, cex = 0.8))
  } else {
    f <- as.factor(g)
    pal <- grDevices::hcl.colors(max(nlevels(f), 2), "Dark 3")[seq_len(nlevels(f))]
    list(col = pal[as.integer(f)], legend = function()
      graphics::legend("topright", legend = levels(f), col = pal, pch = 19, bg = legend_bg(), box.col = NA, cex = 0.8))
  }
}

# Point labels: TRUE for all, FALSE for none, NULL for the default (all if
# there are few points), or a logical / index selection.
label_points <- function(px, py, names, labels, default_max = 40L, sel = NULL) {
  if (is.null(names)) names <- as.character(seq_along(px))
  show <- if (is.null(labels)) {
    if (!is.null(sel)) sel else rep(length(px) <= default_max, length(px))
  } else if (is.logical(labels) && length(labels) == 1) rep(labels, length(px))
  else { s <- rep(FALSE, length(px)); s[labels] <- TRUE; s }
  if (any(show)) graphics::text(px[show], py[show], names[show], pos = 3, cex = 0.7, xpd = NA)
}

legend_bg <- function() grDevices::adjustcolor("white", 0.8)

# A legend in a row above the plot region.
top_legend <- function(legend, fill) {
  graphics::legend("top", legend = legend, fill = fill, horiz = TRUE, bty = "n", cex = 0.8,
                   inset = c(0, -0.01), xpd = NA)
}

zero_lines <- function() graphics::abline(h = 0, v = 0, col = "grey75", lty = 3)

# ---------------------------------------------------------------------------
# Panels

plot_scores <- function(x, comp = NULL, group = NULL, labels = NULL, alpha = 0.05, ...) {
  s <- all_scores(x)
  k <- ncol(s$m)
  comp <- check_comp(comp %||% default_comp(x, k), k)
  gc <- group_colours(plot_groups(x, group), nrow(s$m))
  title <- paste(model_title(x$kind), "scores")
  if (length(comp) == 1) {
    v <- s$m[, comp]
    graphics::plot(seq_along(v), v, col = gc$col, pch = 19, xlab = "observation",
                   ylab = axis_label(colnames(s$m)[comp], s$r2[comp]), main = title, ...)
    graphics::abline(h = 0, col = "grey75", lty = 3)
    label_points(seq_along(v), v, rownames(s$m), labels)
  } else {
    a <- s$m[, comp[1]]
    b <- s$m[, comp[2]]
    ax <- tryCatch(rs_t2_ellipse(x$json, comp[1], comp[2], alpha), error = function(e) NULL)
    th <- seq(0, 2 * pi, length.out = 200)
    ex <- if (is.null(ax)) NULL else ax[1] * cos(th)
    ey <- if (is.null(ax)) NULL else ax[2] * sin(th)
    graphics::plot(a, b, col = gc$col, pch = 19, xlim = range(a, ex), ylim = range(b, ey),
                   xlab = axis_label(colnames(s$m)[comp[1]], s$r2[comp[1]]),
                   ylab = axis_label(colnames(s$m)[comp[2]], s$r2[comp[2]]), main = title, ...)
    zero_lines()
    if (!is.null(ax)) graphics::lines(ex, ey, col = "grey40", lty = 2)
    outside <- if (is.null(ax)) NULL else (a / ax[1])^2 + (b / ax[2])^2 > 1
    label_points(a, b, rownames(s$m), labels, sel = outside)
  }
  gc$legend()
}

plot_loadings <- function(x, comp = NULL, labels = NULL, ...) {
  l <- all_loadings(x)
  k <- ncol(l)
  comp <- check_comp(comp %||% default_comp(x, k), k)
  title <- paste(model_title(x$kind), "loadings")
  if (length(comp) == 1) {
    v <- l[, comp]
    graphics::plot(seq_along(v), v, type = "h", xlab = "variable", ylab = colnames(l)[comp],
                   main = title, ...)
    graphics::abline(h = 0, col = "grey75")
    label_points(seq_along(v), v, rownames(l), labels, default_max = 30L)
  } else {
    graphics::plot(l[, comp[1]], l[, comp[2]], pch = 19, col = "grey30",
                   xlab = colnames(l)[comp[1]], ylab = colnames(l)[comp[2]], main = title, ...)
    zero_lines()
    label_points(l[, comp[1]], l[, comp[2]], rownames(l), labels)
  }
}

plot_splot <- function(x, labels = NULL, component = 1L, n_label = 10L, ...) {
  if (is.null(x$p_corr)) stop("the S-plot needs an OPLS model")
  pc <- x$p_cov[, component]
  pr <- x$p_corr[, component]
  graphics::plot(pc, pr, pch = 19, col = grDevices::adjustcolor("grey20", 0.6),
                 xlab = "p(cov)", ylab = "p(corr)", ylim = c(-1, 1),
                 main = paste(model_title(x$kind), "S-plot"), ...)
  zero_lines()
  top <- order(-abs(pr))[seq_len(min(n_label, length(pr)))]
  sel <- seq_along(pr) %in% top
  label_points(pc, pr, rownames(x$p_corr) %||% x$xnames, labels, sel = sel)
}

plot_vip <- function(x, top = 30L, ...) {
  v <- if (!is.null(x$vip_pred)) x$vip_pred else x$vip
  if (is.null(v)) stop("the model has no VIP")
  if (is.null(names(v))) names(v) <- x$xnames %||% seq_along(v)
  v <- sort(v, decreasing = TRUE)[seq_len(min(top, length(v)))]
  graphics::barplot(rev(v), horiz = TRUE, las = 1, cex.names = 0.7,
                    col = ifelse(rev(v) >= 1, "steelblue", "grey70"),
                    xlab = if (!is.null(x$vip_pred)) "VIP (predictive)" else "VIP",
                    main = paste(model_title(x$kind), "VIP"), ...)
  graphics::abline(v = 1, lty = 2, col = "grey40")
}

plot_summary <- function(x, ...) {
  main <- paste(model_title(x$kind), "summary")
  if (x$kind == "pca") {
    m <- rbind("R2X(cum)" = x$r2x_cum, "Q2(cum)" = x$q2_cum %||% numeric(0))
    m <- m[vapply(seq_len(nrow(m)), function(i) length(m[i, ]) > 0, logical(1)), , drop = FALSE]
    colnames(m) <- colnames(x$scores)
  } else if (has_ortho(x)) {
    v <- c("R2X(cum)" = x$r2x_total, "R2Y(cum)" = x$r2y, "Q2(cum)" = x$q2 %||% NA)
    m <- matrix(v, ncol = 1, dimnames = list(names(v), sprintf("%d+%d", x$n_pred, x$n_ortho)))
  } else if (!is.null(x$r2y_cum)) {
    m <- rbind("R2X(cum)" = x$r2x_cum, "R2Y(cum)" = x$r2y_cum)
    if (length(x$q2_cum)) m <- rbind(m, "Q2(cum)" = x$q2_cum)
    colnames(m) <- colnames(x$scores)
  } else if (x$kind == "o2pls") {
    v <- c(R2X = x$r2x, R2Y = x$r2y, Q2X = x$q2x %||% NA, Q2Y = x$q2y %||% NA)
    m <- matrix(v, ncol = 1, dimnames = list(names(v), "model"))
  } else stop("no summary for this model")
  cols <- c("grey60", "steelblue", "darkorange", "seagreen")[seq_len(nrow(m))]
  lo <- min(0, m, na.rm = TRUE)
  graphics::barplot(m, beside = TRUE, col = cols, ylim = c(lo, 1.15), yaxt = "n", main = main, ...)
  graphics::axis(2, at = pretty(c(lo, 1)))
  graphics::abline(h = 0, col = "grey40")
  top_legend(rownames(m), cols)
}

plot_diagnostics <- function(x, labels = NULL, ...) {
  if (is.null(x$t2)) stop("the model has no diagnostics")
  t2 <- x$t2
  dm <- x$dmodx
  graphics::plot(t2, dm, pch = 19, col = "grey30", xlab = "Hotelling T2", ylab = "DModX",
                 xlim = range(0, t2, x$t2_limit), ylim = range(0, dm, x$dmodx_limit),
                 main = paste(model_title(x$kind), "outliers"), ...)
  graphics::abline(v = x$t2_limit, h = x$dmodx_limit, lty = 2, col = "firebrick")
  out <- t2 > x$t2_limit | dm > x$dmodx_limit
  label_points(t2, dm, names(t2) %||% x$obsnames, labels, sel = out)
}

plot_predicted <- function(x, response = 1L, labels = NULL, ...) {
  y <- x$data$y
  if (is.null(y)) stop("observed responses are needed: fit with keep_data = TRUE (not for DA)")
  f <- x$fitted[, response]
  obs <- y[, response]
  cv <- if (!is.null(x$cv_predictions)) x$cv_predictions[, response] else NULL
  r <- range(obs, f, cv)
  graphics::plot(obs, f, pch = 19, col = "steelblue", xlim = r, ylim = r, xlab = "observed",
                 ylab = "predicted", main = paste(model_title(x$kind), "predictions"), ...)
  if (!is.null(cv)) graphics::points(obs, cv, pch = 1, col = "darkorange")
  graphics::abline(0, 1, col = "grey50", lty = 2)
  graphics::legend("topleft", legend = c("fitted", if (!is.null(cv)) "cross-validated"),
                   col = c("steelblue", "darkorange")[seq_len(1 + !is.null(cv))],
                   pch = c(19, 1)[seq_len(1 + !is.null(cv))], bty = "n", cex = 0.8)
  label_points(obs, f, x$obsnames, labels, default_max = 0L)
}

plot_coefficients <- function(x, response = 1L, top = 30L, ...) {
  b <- x$coefficients
  if (is.null(b)) stop("the model has no coefficients")
  v <- b[, response]
  if (is.null(names(v))) names(v) <- x$xnames %||% seq_along(v)
  if (length(v) > top) v <- v[order(-abs(v))[seq_len(top)]]
  graphics::barplot(v, las = 2, cex.names = 0.7, col = ifelse(v > 0, "steelblue", "firebrick"),
                    ylab = "coefficient (scaled)",
                    main = paste(model_title(x$kind), "coefficients", colnames(b)[response] %||% ""), ...)
  graphics::abline(h = 0)
}

plot_contribution <- function(x, ...) {
  if (!is.null(x$contribution)) {
    m <- x$contribution
    cols <- grDevices::hcl.colors(max(nrow(m), 2), "Dark 3")[seq_len(nrow(m))]
    graphics::barplot(m, col = cols, ylim = c(0, 1.12), yaxt = "n", ylab = "contribution",
                      main = paste(model_title(x$kind), "block contributions"), ...)
    graphics::axis(2, at = seq(0, 1, 0.2))
    top_legend(rownames(m), cols)
  } else if (!is.null(x$block_importance)) {
    v <- x$block_importance
    if (is.null(names(v))) names(v) <- x$block_names %||% seq_along(v)
    graphics::barplot(v, col = "steelblue", ylab = "block importance",
                      main = paste(model_title(x$kind), "block importance"), ...)
  } else stop("block contributions need a multiblock or consensus model")
}

# ---------------------------------------------------------------------------
# Permutation test and variable importance

#' SIMCA's validation plot: R2Y and Q2 of the permuted models against the
#' correlation of the permuted with the original response, with lines from
#' the intercepts to the original model.
plot.chemo_permutation <- function(x, ...) {
  r <- range(0, x$perm_r2y, x$perm_q2, x$r2y, x$q2, x$intercept_q2, x$intercept_r2y, 1)
  graphics::plot(x$similarity, x$perm_r2y, pch = 19, col = "seagreen", xlim = c(0, 1), ylim = r,
                 xlab = "correlation with the original response", ylab = "R2Y, Q2",
                 main = sprintf("Permutation test (%d)", length(x$perm_q2)), ...)
  graphics::points(x$similarity, x$perm_q2, pch = 15, col = "steelblue")
  graphics::points(c(1, 1), c(x$r2y, x$q2), pch = c(19, 15), col = c("seagreen", "steelblue"), cex = 1.6)
  graphics::segments(0, x$intercept_r2y, 1, x$r2y, col = "seagreen", lty = 2)
  graphics::segments(0, x$intercept_q2, 1, x$q2, col = "steelblue", lty = 2)
  graphics::abline(h = 0, col = "grey75")
  graphics::legend("bottomright", bty = "n", cex = 0.8, pch = c(19, 15), col = c("seagreen", "steelblue"),
                   legend = c(sprintf("R2Y  p = %.3g", x$p_r2y), sprintf("Q2  p = %.3g", x$p_q2)))
  invisible(x)
}

#' Selectivity ratio or sMC per variable: the `top` largest, filled where
#' p < `alpha`; for the selectivity ratio with the F(N - 1, N - 2) limit.
plot.chemo_importance <- function(x, top = 30L, alpha = 0.05, ...) {
  stat <- if ("sr" %in% names(x)) "sr" else "f"
  v <- stats::setNames(x[[stat]], rownames(x))
  sig <- x$p < alpha
  o <- order(-v)[seq_len(min(top, length(v)))]
  graphics::barplot(rev(v[o]), horiz = TRUE, las = 1, cex.names = 0.7,
                    col = ifelse(rev(sig[o]), "steelblue", "grey70"),
                    xlab = if (stat == "sr") "selectivity ratio" else "sMC F",
                    main = if (stat == "sr") "Selectivity ratio" else "sMC", ...)
  n <- length(attr(x, "scores"))
  if (n > 2) {
    lim <- if (stat == "sr") stats::qf(1 - alpha, n - 1, n - 2) else stats::qf(1 - alpha, 1, n - 2)
    graphics::abline(v = lim, lty = 2, col = "grey40")
  }
  invisible(x)
}
