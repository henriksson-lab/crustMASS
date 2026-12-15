# Comparison with R ropls (Bioconductor) on its sacurine dataset, as in
# chemo/tests/ropls.rs: same scores, loadings, weights, VIP and model
# statistics. ropls rounds R2 and Q2 in its tables to three digits.
if (!requireNamespace("ropls", quietly = TRUE)) {
  message("ropls not installed: comparison skipped")
  quit(save = "no")
}
library(chemo)
data(sacurine, package = "ropls")
x <- sacurine$dataMatrix
meta <- sacurine$sampleMetadata

tol <- 1e-6
round_tol <- 6e-4

# Columns equal up to sign.
same_cols <- function(what, ours, theirs, tol) {
  ours <- as.matrix(ours); theirs <- as.matrix(theirs)
  stopifnot(identical(dim(ours), dim(theirs)))
  for (k in seq_len(ncol(ours))) {
    s <- sign(sum(ours[, k] * theirs[, k]))
    d <- max(abs(ours[, k] - s * theirs[, k])) / max(1, max(abs(theirs[, k])))
    if (d > tol) stop(sprintf("%s[, %d]: max relative difference %g", what, k, d))
  }
}
close <- function(what, ours, theirs, tol) {
  d <- max(abs(unname(ours) - unname(theirs)))
  if (d > tol) stop(sprintf("%s: max difference %g", what, d))
}

compare_opls <- function(name, y, ortho = NA, scaling = "standard") {
  r <- ropls::opls(x, y, predI = 1, orthoI = ortho, permI = 0, scaleC = scaling,
                   info.txtC = "none", fig.pdfC = "none")
  ours_scaling <- c(standard = "uv", pareto = "pareto", center = "center")[[scaling]]
  m <- chemo::opls(x, y, ortho = if (is.na(ortho)) NULL else ortho, scaling = ours_scaling,
                   y_scaling = ours_scaling)
  stopifnot(m$n_ortho == ncol(r@orthoScoreMN))
  same_cols(paste(name, "scores"), m$scores, r@scoreMN, tol)
  same_cols(paste(name, "loadings"), m$loadings, r@loadingMN, tol)
  same_cols(paste(name, "weights"), m$weights, r@weightMN, tol)
  same_cols(paste(name, "ortho scores"), m$ortho_scores, r@orthoScoreMN, tol)
  same_cols(paste(name, "ortho loadings"), m$ortho_loadings, r@orthoLoadingMN, tol)
  close(paste(name, "VIP pred"), m$vip_pred / r@vipVn, 1, tol)
  close(paste(name, "VIP ortho"), m$vip_ortho / r@orthoVipVn, 1, tol)
  s <- r@summaryDF
  close(paste(name, "R2X(cum)"), m$r2x_total, s[["R2X(cum)"]], round_tol)
  close(paste(name, "R2Y(cum)"), m$r2y, s[["R2Y(cum)"]], round_tol)
  close(paste(name, "Q2(cum)"), m$q2, s[["Q2(cum)"]], round_tol)
  cat(sprintf("ok  %-28s ortho %d  R2Y %.3f  Q2 %.3f\n", name, m$n_ortho, m$r2y, m$q2))
  m
}

invisible(compare_opls("OPLS-DA gender, autofit", meta$gender))
invisible(compare_opls("OPLS-DA gender, 1 ortho", meta$gender, ortho = 1))
invisible(compare_opls("OPLS age, 2 ortho", meta$age, ortho = 2))
invisible(compare_opls("OPLS age, pareto", meta$age, ortho = 1, scaling = "pareto"))

# PCA and PLS.
r <- ropls::opls(x, predI = 3, info.txtC = "none", fig.pdfC = "none")
m <- chemo::pca(x, ncomp = 3, cv = 0)
same_cols("PCA scores", m$scores, r@scoreMN, tol)
same_cols("PCA loadings", m$loadings, r@loadingMN, tol)
close("PCA R2X", m$r2x, r@modelDF[, "R2X"], round_tol)
cat("ok  PCA\n")

r <- ropls::opls(x, meta$age, predI = 2, permI = 0, info.txtC = "none", fig.pdfC = "none")
m <- chemo::pls(x, meta$age, ncomp = 2)
same_cols("PLS scores", m$scores, r@scoreMN, tol)
same_cols("PLS weights", m$weights, r@weightMN, tol)
close("PLS VIP", m$vip / r@vipVn, 1, tol)
close("PLS Q2(cum)", utils::tail(m$q2_cum, 1), r@summaryDF[["Q2(cum)"]], round_tol)
close("PLS fitted", m$fitted[, 1], as.numeric(ropls::predict(r)), 1e-6)
cat("ok  PLS\n")
