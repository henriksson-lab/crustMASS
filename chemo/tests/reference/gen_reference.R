# Reference values for chemo from R: base R distributions, DESeq2 (VST),
# OmicsPLS (O2PLS) and multiblock (MB-PLS). These packages are used only as
# black-box numerical references; no code is ported. Inputs are synthetic.
#
# Usage (from the chemo/ directory):
#   Rscript tests/reference/gen_reference.R tests/data
suppressMessages({
  library(jsonlite); library(DESeq2); library(OmicsPLS); library(multiblock)
})
args <- commandArgs(trailingOnly = TRUE)
outDir <- if (length(args) >= 1) args[1] else "tests/data"
dir.create(outDir, showWarnings = FALSE, recursive = TRUE)
mat <- function(m) { m <- unclass(m); attributes(m) <- attributes(m)[c("dim")]; unname(as.matrix(m)) }
save <- function(x, name) writeLines(toJSON(x, digits = NA, na = "null", null = "null", auto_unbox = TRUE,
                                            matrix = "rowmajor"), file.path(outDir, paste0(name, ".json")))

## Distributions ---------------------------------------------------------
p <- c(0.001, 0.01, 0.05, 0.5, 0.9, 0.95, 0.99, 0.999)
df1 <- c(1, 2, 3, 7, 24)
df2 <- c(2, 5, 17, 80, 1000)
fq <- list()
for (a in df1) for (b in df2) for (pp in p)
  fq[[length(fq) + 1]] <- c(pp, a, b, qf(pp, a, b), pf(qf(pp, a, b) * 1.1, a, b))
tq <- list(); cq <- list()
for (d in c(1, 3, 10, 50, 500)) for (pp in p) {
  tq[[length(tq) + 1]] <- c(pp, d, qt(pp, d), pt(1.3, d))
  cq[[length(cq) + 1]] <- c(pp, d, qchisq(pp, d), pchisq(d * 1.2, d))
}
nq <- t(sapply(p, function(pp) c(pp, qnorm(pp), pnorm(qnorm(pp) / 2))))
save(list(f = do.call(rbind, fq), t = do.call(rbind, tq), chi2 = do.call(rbind, cq), norm = nq), "dist")

## DESeq2 VST -------------------------------------------------------------
vstRef <- function(counts, name, type) {
  dds <- DESeqDataSetFromMatrix(t(counts), data.frame(row.names = rownames(counts), g = factor(rep(1, nrow(counts)))), ~1)
  dds <- estimateSizeFactors(dds, type = type)
  dds <- suppressMessages(estimateDispersions(dds, fitType = "parametric", quiet = TRUE))
  vsd <- varianceStabilizingTransformation(dds, blind = TRUE, fitType = "parametric")
  co <- attr(dispersionFunction(dds), "coefficients")
  save(list(counts = mat(counts), sizeFactors = unname(sizeFactors(dds)),
            baseMean = unname(mcols(dds)$baseMean), dispGeneEst = unname(mcols(dds)$dispGeneEst),
            asymptDisp = unname(co["asymptDisp"]), extraPois = unname(co["extraPois"]),
            vst = mat(t(assay(vsd)))), name)
  cat(name, "a0", co, "\n")
}
set.seed(11)
n <- 12; g <- 400
mu <- exp(rnorm(g, 4, 1.5))
sf <- exp(rnorm(n, 0, 0.3))
disp <- 0.05 + 1 / mu
counts <- t(sapply(1:g, function(j) rnbinom(n, mu = mu[j] * sf, size = 1 / disp[j])))
counts <- t(counts)                       # samples x genes
counts <- counts[, colSums(counts) > 0]
rownames(counts) <- sprintf("s%02d", 1:n)
vstRef(counts, "deseq2_ratio", "ratio")
set.seed(12)
mu2 <- exp(rnorm(g, 1, 1.5))
counts2 <- t(sapply(1:g, function(j) rnbinom(n, mu = mu2[j] * sf, size = 1 / (0.1 + 1 / mu2[j]))))
counts2 <- t(counts2)
counts2 <- counts2[, colSums(counts2 > 0) >= 2]
rownames(counts2) <- sprintf("s%02d", 1:n)
vstRef(counts2, "deseq2_poscounts", "poscounts")

## OmicsPLS O2PLS ---------------------------------------------------------
set.seed(21)
n <- 40
joint <- matrix(rnorm(n * 2), n)
xo <- rnorm(n) * 2; yo <- rnorm(n) * 1.5
X <- joint %*% matrix(rnorm(2 * 15), 2) + xo %o% rnorm(15) + matrix(rnorm(n * 15, sd = 0.4), n)
Y <- joint %*% matrix(rnorm(2 * 8), 2) + yo %o% rnorm(8) + matrix(rnorm(n * 8, sd = 0.4), n)
X <- scale(X, scale = FALSE); Y <- scale(Y, scale = FALSE)
Xtest <- X[1:5, ] + 0.1
for (cfg in list(c(2, 1, 1), c(1, 0, 0), c(2, 2, 1), c(1, 1, 2))) {
  f <- o2m(X, Y, cfg[1], cfg[2], cfg[3])
  save(list(x = mat(X), y = mat(Y), xtest = mat(Xtest), n = cfg[1], nx = cfg[2], ny = cfg[3],
            W = mat(f$W.), C = mat(f$C.), Tt = mat(f$Tt), U = mat(f$U),
            W_Yosc = mat(f$W_Yosc), T_Yosc = mat(f$T_Yosc), P_Yosc = mat(f$P_Yosc.),
            C_Xosc = mat(f$C_Xosc), U_Xosc = mat(f$U_Xosc), P_Xosc = mat(f$P_Xosc.),
            B_T = mat(f$B_T.), B_U = mat(f$B_U),
            R2X = f$R2X, R2Y = f$R2Y, R2Xcorr = f$R2Xcorr, R2Ycorr = f$R2Ycorr,
            R2X_YO = f$R2X_YO, R2Y_XO = f$R2Y_XO, R2Xhat = f$R2Xhat, R2Yhat = f$R2Yhat,
            Ypred = mat(predict(f, Xtest, XorY = "X"))),
       sprintf("o2pls_%d%d%d", cfg[1], cfg[2], cfg[3]))
}

## multiblock MB-PLS -------------------------------------------------------
set.seed(31)
n <- 30
lat <- matrix(rnorm(n * 2), n)
B1 <- lat %*% matrix(rnorm(2 * 6), 2) + matrix(rnorm(n * 6, sd = 0.5), n)
B2 <- lat %*% matrix(rnorm(2 * 10), 2) + matrix(rnorm(n * 10, sd = 0.5), n)
B3 <- matrix(rnorm(n * 4), n)
yb <- cbind(lat[, 1] + 0.3 * rnorm(n))
m <- mbpls(X = list(B1, B2, B3), Y = yb, ncomp = 3, scale = TRUE, blockScale = "sqrtnvar")
save(list(blocks = list(mat(B1), mat(B2), mat(B3)), y = mat(yb),
          superScores = mat(scores(m)), loadingWeights = mat(m$loading.weights),
          blockScores = lapply(m$blockScores, mat), blockLoadings = lapply(m$blockLoadings, mat)),
     "mbpls")
cat("done\n")
