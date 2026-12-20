# QC correction and filters, checked against the same steps written with
# stats::lowess and approx.
library(chemo)

check <- function(what, ok) {
  if (!isTRUE(ok)) stop("failed: ", what)
  cat("ok ", what, "\n")
}
near <- function(a, b, tol = 1e-9) isTRUE(max(abs(unname(a) - unname(b))) <= tol)

set.seed(7)
n <- 60
p <- 5L
order <- sample(n) + 100               # injection order, rows not sorted by it
pos <- rank(order)
batch <- ifelse(pos <= 30, "b1", "b2")
qc <- (pos - 1) %% 30 %% 4 == 0 | (pos - 1) %% 30 == 29
truth <- matrix(rlnorm(n * p, 7, 0.3), n, p, dimnames = list(paste0("s", 1:n), paste0("f", 1:p)))
truth[qc, ] <- rep(exp(7), each = sum(qc))
t01 <- ((pos - 1) %% 30) / 29
drift <- outer(ifelse(batch == "b1", 1, 0.7) * (1 + 0.3 * t01), seq(1, 1.4, length.out = p), "^")
x <- truth * drift * matrix(rnorm(n * p, 1, 0.01), n, p)

r <- qc_correct(x, order, qc, batch, span = 0.8)

# The same correction in plain R.
ref <- function(x, order, qc, batch, span) {
  out <- x
  for (j in seq_len(ncol(x))) {
    refv <- median(x[qc, j])
    for (b in unique(batch)) {
      rows <- which(batch == b)
      q <- rows[qc[rows]]
      q <- q[order(order[q])]
      f <- lowess(order[q], x[q, j], f = span, iter = 3, delta = 0)
      tr <- approx(f$x, f$y, xout = order[rows], rule = 2)$y
      out[rows, j] <- x[rows, j] / tr * refv
    }
  }
  out
}
check("matches lowess + approx", near(r$x, ref(x, order, qc, batch, 0.8), 1e-9))
check("names kept", identical(dimnames(r$x), dimnames(x)) && identical(names(r$reference), colnames(x)))
check("fits per batch", identical(dim(r$fits), c(2L, p)) && all(r$fits == "lowess") &&
        identical(rownames(r$fits), c(batch[1], setdiff(c("b1", "b2"), batch[1]))))
check("QC RSD drops", all(r$rsd_after < r$rsd_before / 3))
check("rsd_after is qc_rsd", near(r$rsd_after, qc_rsd(r$x, qc)))
check("trend relation", near(r$x * r$trend, sweep(x, 2, r$reference, "*"), 1e-6))
check("QC given as row indices", near(qc_correct(x, order, which(qc), batch, span = 0.8)$x, r$x, 0))
out <- capture.output(print(r))
check("print", any(grepl("Median QC RSD", out)))

rm_ <- qc_correct(x, order, qc, batch, method = "median")
check("median trend: per-batch QC medians agree", {
  meds <- sapply(c("b1", "b2"), function(b) apply(rm_$x[qc & batch == b, ], 2, median))
  near(meds[, 1], meds[, 2], 1e-9)
})
la <- qc_correct(log(x), order, qc, batch, correction = "additive", span = 0.8)
check("additive", near(la$x, log(x) - la$trend + rep(la$reference, each = n), 1e-12))

xm <- x
xm[which(qc & batch == "b2")[-(1:2)], 1] <- NA
r2 <- qc_correct(xm, order, qc, batch)
check("too few QC -> median", r2$fits["b2", "f1"] == "median" && r2$fits["b1", "f1"] == "lowess")
e <- tryCatch(qc_correct(x, order[-1], qc), error = function(e) conditionMessage(e))
check("order length checked", grepl("one value per row", e))
e <- tryCatch(qc_correct(x, order, rep(FALSE, n)), error = function(e) conditionMessage(e))
check("no QC is an error", grepl("no QC", e))
check("one batch", nrow(qc_correct(x, order, qc)$fits) == 1L)

# batch correction without QC
bc <- batch_correct(x, batch)
check("batch medians agree", {
  m1 <- apply(bc[batch == "b1", ], 2, median)
  m2 <- apply(bc[batch == "b2", ], 2, median)
  near(m1, m2, 1e-9)
})

# metrics and filters
qr <- qc_rsd(x, qc)
check("qc_rsd", near(qr, apply(x[qc, ], 2, function(v) 100 * sd(v) / mean(v)), 1e-10))
dr <- d_ratio(x, qc)
check("d_ratio", near(dr, 100 * apply(x[qc, ], 2, sd) / apply(x[!qc, ], 2, sd), 1e-10))
blank <- rep(c(TRUE, FALSE), c(3, n - 3))
xb <- x
xb[blank, ] <- c(1, 2, NA)
xb[blank, 2] <- 2000
br <- blank_ratio(xb, blank)
check("blank_ratio", near(br[1], median(xb[!blank, 1]) / 1, 1e-10))
check("filter_blank", identical(unname(filter_blank(xb, blank, min_ratio = 3)), c(TRUE, FALSE, TRUE, TRUE, TRUE)))
g <- rep(c("A", "B"), length.out = n)
xn <- x
xn[g == "A", 3] <- NA
xn[which(g == "B")[1:20], 4] <- NA
xn[which(g == "A")[1:10], 4] <- NA
mf <- missing_fraction(xn, g)
check("missing_fraction", identical(dimnames(mf), list(colnames(x), c("A", "B"))) &&
        mf["f3", "A"] == 1 && mf["f3", "B"] == 0 && near(mf["f4", ], c(1 / 3, 2 / 3)))
keep <- filter_missing(xn, g, 0.8)
check("filter_missing", identical(unname(keep), c(TRUE, TRUE, TRUE, FALSE, TRUE)))
check("zero_is_missing", missing_fraction(replace(x, 1, 0), g, TRUE)["f1", g[1]] > 0)

grDevices::pdf(NULL)
check("plots", isTRUE(tryCatch({ plot(r); plot(r, feature = "f3"); plot(r, "rsd"); TRUE },
                               error = function(e) conditionMessage(e))))
invisible(grDevices::dev.off())
