# QC-based drift and batch correction, QC metrics and feature filters.
# Rows are injections, columns are features; the computations run in Rust
# (chemo::qc).

# A logical row mask from a logical vector or row indices.
as_mask <- function(m, n, what) {
  if (is.null(m)) stop(what, " is needed")
  if (is.numeric(m) && !(length(m) == n && all(m %in% c(0, 1)))) {
    if (anyNA(m) || any(m < 1 | m > n)) stop(what, ": row indices out of range")
    v <- logical(n)
    v[m] <- TRUE
    m <- v
  }
  m <- as.logical(m)
  if (length(m) != n) stop(what, ": one value per row is needed")
  if (anyNA(m)) stop(what, " must not be missing")
  as.integer(m)
}

# Labels as codes in order of first appearance, with their names.
as_labels <- function(l, n, what) {
  if (length(l) != n) stop(what, ": one value per row is needed")
  if (anyNA(l)) stop(what, " must not be missing")
  l <- as.character(l)
  lev <- unique(l)
  list(codes = match(l, lev), levels = lev)
}

#' QC-based signal drift and batch correction.
#'
#' For every feature and batch, a robust LOWESS trend (or the median) of the
#' QC injections against injection order is divided out (or subtracted) and
#' the feature's overall QC median is put back. Between QC injections the
#' trend is interpolated linearly; before the first and after the last QC
#' of a batch it is held constant.
qc_correct <- function(x, order, qc, batch = NULL, method = c("lowess", "median"), span = 0.75,
                       iterations = 3L, correction = c("multiplicative", "additive"), min_qc = 5L) {
  x <- as_x(x)
  n <- nrow(x)
  if (length(order) != n) stop("order: one value per row is needed")
  q <- as_mask(qc, n, "qc")
  b <- if (is.null(batch)) list(codes = integer(0), levels = "1") else as_labels(batch, n, "batch")
  method <- match.arg(method)
  correction <- match.arg(correction)
  r <- rs_qc_correct(x, as.double(order), q, as.integer(b$codes), method, as.double(span),
                     as.integer(iterations), correction, as.integer(min_qc))
  dimnames(r$corrected) <- dimnames(x)
  dimnames(r$trend) <- dimnames(x)
  names(r$reference) <- colnames(x)
  batches <- if (is.null(batch)) "1" else b$levels[r$batches]
  fits <- matrix(r$fits, nrow = length(batches), dimnames = list(batches, colnames(x)))
  structure(list(x = r$corrected, trend = r$trend, reference = r$reference, fits = fits,
                 original = x, order = as.double(order), qc = as.logical(q),
                 batch = if (is.null(batch)) rep("1", n) else as.character(batch),
                 method = method, correction = correction,
                 rsd_before = qc_rsd(x, q == 1L), rsd_after = qc_rsd(r$corrected, q == 1L)),
            class = "chemo_qc")
}

print.chemo_qc <- function(x, ...) {
  cat("QC ", x$method, " correction (", x$correction, ") of ", ncol(x$x), " features, ",
      nrow(x$x), " injections (", sum(x$qc), " QC) in ", nrow(x$fits), " batch",
      if (nrow(x$fits) > 1) "es", "\n", sep = "")
  tab <- table(factor(x$fits, levels = c("lowess", "median", "none")))
  cat("Batch x feature trends: ", paste(names(tab), tab, sep = " ", collapse = ", "), "\n", sep = "")
  med <- function(v) stats::median(v, na.rm = TRUE)
  cat(sprintf("Median QC RSD: %.1f%% before, %.1f%% after\n", med(x$rsd_before), med(x$rsd_after)))
  invisible(x)
}

#' Plot of a QC correction: one feature against injection order before and
#' after correction (`type = "feature"`), or QC RSD before against after
#' (`type = "rsd"`).
plot.chemo_qc <- function(x, type = c("feature", "rsd"), feature = 1L, ...) {
  type <- match.arg(type)
  if (type == "rsd") {
    lim <- range(c(x$rsd_before, x$rsd_after), finite = TRUE)
    graphics::plot(x$rsd_before, x$rsd_after, xlim = lim, ylim = lim, pch = 19,
                   col = grDevices::adjustcolor("grey20", 0.5), xlab = "QC RSD before (%)",
                   ylab = "QC RSD after (%)", main = "QC relative standard deviation", ...)
    graphics::abline(0, 1, lty = 2, col = "grey50")
    return(invisible(x))
  }
  j <- if (is.character(feature)) match(feature, colnames(x$x)) else as.integer(feature)
  if (length(j) != 1L || is.na(j) || j < 1L || j > ncol(x$x)) stop("no such feature")
  name <- colnames(x$x)[j] %||% paste("feature", j)
  op <- graphics::par(mfrow = c(2, 1), mar = c(4.2, 4.2, 2.5, 1))
  on.exit(graphics::par(op))
  o <- order(x$order)
  col <- ifelse(x$qc, "firebrick", grDevices::adjustcolor("grey30", 0.6))
  pch <- ifelse(x$qc, 19, 1)
  bounds <- function() {
    b <- x$batch[o]
    cut <- which(b[-1] != b[-length(b)])
    if (length(cut)) graphics::abline(v = (x$order[o][cut] + x$order[o][cut + 1]) / 2, lty = 3, col = "grey50")
  }
  graphics::plot(x$order, x$original[, j], col = col, pch = pch, xlab = "Injection order",
                 ylab = "Value", main = paste(name, "before"), ...)
  bounds()
  for (b in unique(x$batch)) {
    k <- o[x$batch[o] == b]
    graphics::lines(x$order[k], x$trend[k, j], col = "firebrick", lwd = 2)
  }
  graphics::plot(x$order, x$x[, j], col = col, pch = pch, xlab = "Injection order",
                 ylab = "Value", main = paste(name, "after"), ...)
  bounds()
  graphics::abline(h = x$reference[j], col = "firebrick", lty = 2)
  graphics::legend("topright", c("QC", "sample"), col = c("firebrick", "grey30"), pch = c(19, 1),
                   bty = "n", horiz = TRUE, cex = 0.8)
  invisible(x)
}

#' Batch correction without QC samples: each batch's feature medians (over
#' the `reference` rows, all rows by default) are mapped to the median of
#' the batch medians.
batch_correct <- function(x, batch, reference = NULL, correction = c("multiplicative", "additive")) {
  x <- as_x(x)
  n <- nrow(x)
  b <- as_labels(batch, n, "batch")
  r <- if (is.null(reference)) integer(0) else as_mask(reference, n, "reference")
  m <- rs_batch_median_correct(x, as.integer(b$codes), r, match.arg(correction))
  dimnames(m) <- dimnames(x)
  m
}

named <- function(v, x) {
  names(v) <- colnames(x)
  v
}

#' Relative standard deviation (percent) of each feature over the QC rows.
qc_rsd <- function(x, qc) {
  x <- as_x(x)
  named(rs_qc_metric(x, "rsd", as_mask(qc, nrow(x), "qc"), integer(0)), x)
}

#' Dispersion ratio (percent): standard deviation over the QC rows divided
#' by that over the study samples.
d_ratio <- function(x, qc, samples = NULL) {
  x <- as_x(x)
  q <- as_mask(qc, nrow(x), "qc")
  s <- if (is.null(samples)) 1L - q else as_mask(samples, nrow(x), "samples")
  named(rs_qc_metric(x, "d_ratio", q, s), x)
}

#' Ratio of each feature's median over the samples to its mean over the
#' blanks (missing in a blank counts as zero).
blank_ratio <- function(x, blank, samples = NULL) {
  x <- as_x(x)
  b <- as_mask(blank, nrow(x), "blank")
  s <- if (is.null(samples)) 1L - b else as_mask(samples, nrow(x), "samples")
  named(rs_qc_metric(x, "blank_ratio", b, s), x)
}

#' Fraction of missing values per feature (rows) and group (columns).
missing_fraction <- function(x, group, zero_is_missing = FALSE) {
  x <- as_x(x)
  g <- as_labels(group, nrow(x), "group")
  r <- rs_missing_fraction(x, as.integer(g$codes), isTRUE(zero_is_missing))
  f <- r$fraction
  dimnames(f) <- list(colnames(x), g$levels[r$groups])
  f
}

#' Features observed in at least `min_present` of the rows of at least one
#' group (the 80% rule). Returns a logical vector over the columns.
filter_missing <- function(x, group, min_present = 0.8, zero_is_missing = FALSE) {
  if (!is.numeric(min_present) || min_present < 0 || min_present > 1)
    stop("min_present must be in [0, 1]")
  f <- missing_fraction(x, group, zero_is_missing)
  keep <- apply(1 - f >= min_present - 1e-12, 1, any)
  names(keep) <- rownames(f)
  keep
}

#' Features whose blank ratio is at least `min_ratio`. Returns a logical
#' vector over the columns.
filter_blank <- function(x, blank, samples = NULL, min_ratio = 3) {
  r <- blank_ratio(x, blank, samples)
  !is.na(r) & r >= min_ratio
}
