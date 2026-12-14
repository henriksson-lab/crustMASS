# Reference fixtures on real data: the sacurine urine LC-MS dataset shipped
# with ropls (Thevenot et al., J. Proteome Res. 2015; MetaboLights MTBLS404,
# CC0). 183 samples x 109 metabolites (log10 intensities), with age, BMI and
# gender. ropls is used as a black-box numerical reference only.
#
# Hotelling T2 and DModX are not reported by ropls; they are computed here
# from ropls' scores and residuals with SIMCA's formulas, as an independent
# implementation of the same definitions.
#
# Usage (from the chemo/ directory):
#   Rscript tests/ropls/gen_sacurine.R tests/data
suppressMessages({ library(ropls); library(jsonlite) })

args <- commandArgs(trailingOnly = TRUE)
outDir <- if (length(args) >= 1) args[1] else "tests/data"

data(sacurine)
x <- sacurine$dataMatrix
meta <- sacurine$sampleMetadata

mat <- function(m) if (is.null(m) || length(m) == 0) NULL else unname(as.matrix(m))
num <- function(v) if (is.null(v) || length(v) == 0) NULL else unname(as.numeric(v))
save <- function(obj, name)
  writeLines(toJSON(obj, digits = NA, na = "null", null = "null", auto_unbox = TRUE),
             file.path(outDir, paste0(name, ".json")))

save(list(source = "ropls::sacurine (MetaboLights MTBLS404, CC0)",
          samples = rownames(x), variables = colnames(x), x = mat(x),
          age = num(meta$age), bmi = num(meta$bmi), gender = as.character(meta$gender)),
     "sacurine_x")

# SIMCA diagnostics from the model's scores and loadings.
diagnostics <- function(m, xx) {
  ortho <- nrow(m@orthoScoreMN) == nrow(m@scoreMN)
  tt <- if (ortho) cbind(m@scoreMN, m@orthoScoreMN) else m@scoreMN
  pp <- if (ortho) cbind(m@loadingMN, m@orthoLoadingMN) else m@loadingMN
  xs <- scale(xx, center = m@xMeanVn, scale = m@xSdVn)
  e <- xs - tt %*% t(pp)
  n <- nrow(xx); k <- ncol(xx); a <- ncol(tt)
  t2 <- rowSums(sweep(tt^2, 2, apply(tt, 2, function(v) sum(v^2) / (n - 1)), "/"))
  s0 <- sqrt(sum(e^2) / ((n - a - 1) * (k - a)))
  dmodx <- sqrt(rowSums(e^2) / (k - a)) / s0 * sqrt(n / (n - a - 1))
  list(t2 = num(t2), dmodx = num(dmodx),
       t2Limit = a * (n^2 - 1) / (n * (n - a)) * qf(0.95, a, n - a),
       dmodxLimit = sqrt(qf(0.95, k - a, (n - a - 1) * (k - a))))
}

dump <- function(name, yy, ...) {
  m <- opls(x, yy, permI = 0, info.txtC = "none", fig.pdfC = "none", ...)
  mdf <- m@modelDF
  yv <- if (is.null(yy)) NULL else if (is.factor(yy)) as.character(yy) else yy
  out <- c(list(
    name = name,
    params = list(...),
    x = "sacurine_x",
    y = if (is.null(yv)) NULL else if (is.matrix(yv)) mat(yv) else yv,
    levels = if (is.factor(yy)) levels(yy) else NULL,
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
  ), diagnostics(m, x))
  save(out, name)
  cat(name, ": ", m@typeC, " pre=", m@summaryDF$pre, " ort=", m@summaryDF$ort,
      " Q2=", m@summaryDF[["Q2(cum)"]], "\n", sep = "")
}

gender <- meta$gender
dump("sacurine_pca", NULL, predI = 4)
dump("sacurine_pca_pareto", NULL, predI = 3, scaleC = "pareto")
dump("sacurine_plsda", gender)
dump("sacurine_oplsda", gender, predI = 1, orthoI = NA)
dump("sacurine_pls_age", meta$age)
dump("sacurine_opls_age", meta$age, predI = 1, orthoI = NA)
dump("sacurine_pls_age_bmi", cbind(age = meta$age, bmi = meta$bmi))
