# Generate reference fixtures for chemo from R ropls (Bioconductor).
# ropls is used as a black-box numerical reference only; no code is ported.
#
# Usage (from the chemo/ directory):
#   Rscript tests/ropls/gen_fixtures.R tests/data
#
# The input data are synthetic and generated here, so the fixtures carry no
# third-party data.
suppressMessages({ library(ropls); library(jsonlite) })

args <- commandArgs(trailingOnly = TRUE)
outDir <- if (length(args) >= 1) args[1] else "tests/data"
dir.create(outDir, showWarnings = FALSE, recursive = TRUE)

set.seed(20261214)
n <- 42; p <- 25
lat <- matrix(rnorm(n * 3), n)              # t1 predictive, t2/t3 orthogonal
lat[, 2] <- lat[, 2] * 3                    # strong orthogonal variation
load <- matrix(rnorm(3 * p), 3)
x <- lat %*% load + matrix(rnorm(n * p, sd = 0.7), n)
x <- sweep(x, 2, runif(p, 25, 60), "+")      # positive values, distinct means
x <- sweep(x, 2, runif(p, 0.5, 4), "*")     # distinct scales
colnames(x) <- sprintf("v%02d", 1:p)
rownames(x) <- sprintf("s%02d", 1:n)
y <- 2 * lat[, 1] + rnorm(n, sd = 0.5)
y2 <- cbind(y1 = y, y2 = -lat[, 1] + 0.8 * lat[, 3] + rnorm(n, sd = 0.5))
cls <- factor(ifelse(y > median(y), "B", "A"))
xna <- x
set.seed(7)
xna[sample(length(xna), round(0.05 * length(xna)))] <- NA

mat <- function(m) if (is.null(m) || length(m) == 0) NULL else unname(as.matrix(m))
num <- function(v) if (is.null(v) || length(v) == 0) NULL else unname(as.numeric(v))

dump <- function(name, xx, yy, ...) {
  m <- opls(xx, yy, permI = 0, info.txtC = "none", fig.pdfC = "none", ...)
  mdf <- m@modelDF
  yv <- if (is.null(yy)) NULL else if (is.factor(yy)) as.character(yy) else yy
  out <- list(
    name = name,
    params = list(...),
    x = mat(xx),
    y = if (is.null(yv)) NULL else if (is.matrix(yv)) mat(yv) else yv,
    typeC = m@typeC,
    xMean = num(m@xMeanVn), xSd = num(m@xSdVn),
    yMean = num(m@yMeanVn), ySd = num(m@ySdVn),
    modelDF = list(
      rows = rownames(mdf),
      R2X = num(mdf[, "R2X"]), R2Xcum = num(mdf[, "R2X(cum)"]),
      R2Y = if ("R2Y" %in% colnames(mdf)) num(mdf[, "R2Y"]) else NULL,
      R2Ycum = if ("R2Y(cum)" %in% colnames(mdf)) num(mdf[, "R2Y(cum)"]) else NULL,
      Q2 = if ("Q2" %in% colnames(mdf)) num(mdf[, "Q2"]) else NULL,
      Q2cum = if ("Q2(cum)" %in% colnames(mdf)) num(mdf[, "Q2(cum)"]) else NULL),
    summary = as.list(getSummaryDF(m)),
    pcaVar = num(m@pcaVarVn),
    scores = mat(m@scoreMN), loadings = mat(m@loadingMN),
    weights = mat(m@weightMN), weightStar = mat(m@weightStarMN),
    c = mat(m@cMN), u = mat(m@uMN),
    orthoScores = mat(m@orthoScoreMN), orthoLoadings = mat(m@orthoLoadingMN),
    orthoWeights = mat(m@orthoWeightMN),
    vip = num(m@vipVn), orthoVip = num(m@orthoVipVn),
    coef = mat(tryCatch(coef(m), error = function(e) NULL)),
    fitted = mat(tryCatch(fitted(m), error = function(e) NULL)),
    yPredTrain = if (!is.null(yy) && !is.factor(yy)) mat(predict(m)) else NULL
  )
  writeLines(toJSON(out, digits = NA, na = "null", null = "null", auto_unbox = TRUE),
             file.path(outDir, paste0(name, ".json")))
  cat(name, ": ", m@typeC, " pre=", m@summaryDF$pre, " ort=", m@summaryDF$ort, "\n", sep = "")
}

dump("pca_svd", x, NULL, predI = 3)
dump("pca_pareto", x, NULL, predI = 3, scaleC = "pareto")
dump("pca_center", x, NULL, predI = 2, scaleC = "center")
dump("pca_log10", x, NULL, predI = 2, log10L = TRUE)
dump("pca_na", xna, NULL, predI = 3)
dump("pls_1", x, y, predI = 3)
dump("pls_auto", x, y)
dump("pls_multi", x, y2, predI = 3)
dump("pls_na", xna, y, predI = 2)
dump("plsda", x, cls, predI = 2)
dump("opls_2", x, y, predI = 1, orthoI = 2)
dump("opls_auto", x, y, predI = 1, orthoI = NA)
dump("oplsda_1", x, cls, predI = 1, orthoI = 1)
dump("oplsda_auto", x, cls, predI = 1, orthoI = NA)
dump("opls_pareto", x, y, predI = 1, orthoI = 2, scaleC = "pareto")
dump("opls_na", xna, y, predI = 1, orthoI = 1)
