# Jack-knife reference from the R pls package (GPL; black-box use only):
# coefficients of PLS models refitted without each of 7 interleaved CV
# segments, and their jack-knife variances (var.jack; the Martens and Martens
# 2000 estimator with use.mean = FALSE, Tukey's with TRUE).
#
# X and Y are scaled once, globally (as in SIMCA and ropls cross-validation),
# and pls is told not to centre or scale again within segments. Data: the
# sacurine dataset from ropls (MetaboLights MTBLS404, CC0), via
# tests/data/sacurine_x.json.
#
# Usage (from the chemo/ directory):
#   Rscript tests/reference/gen_jackknife.R tests/data
suppressMessages({ library(pls); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
outDir <- if (length(args) >= 1) args[1] else "tests/data"

d <- fromJSON(file.path(outDir, "sacurine_x.json"))
x <- d$x
uv <- function(m) { m <- as.matrix(m); sweep(sweep(m, 2, colMeans(m)), 2, apply(m, 2, sd), "/") }
xs <- uv(x)

run <- function(name, y, ncomp) {
  ys <- uv(y)
  fit <- plsr(ys ~ xs, ncomp = ncomp, scale = FALSE, center = FALSE, validation = "CV",
              segments = 7, segment.type = "interleaved", jackknife = TRUE)
  b <- fit$coefficients[, , ncomp, drop = FALSE]
  segB <- fit$validation$coefficients[, , ncomp, , drop = TRUE]
  out <- list(
    name = name, ncomp = ncomp, y = unname(as.matrix(y)),
    segments = lapply(fit$validation$segments, function(s) as.integer(s) - 1L),
    coef = unname(matrix(b, dim(b)[1], dim(b)[2])),
    segmentCoef = lapply(seq_len(dim(fit$validation$coefficients)[4]), function(g)
      unname(matrix(fit$validation$coefficients[, , ncomp, g], dim(b)[1], dim(b)[2]))),
    varMartens = unname(matrix(var.jack(fit, ncomp = ncomp, use.mean = FALSE), dim(b)[1], dim(b)[2])),
    varTukey = unname(matrix(var.jack(fit, ncomp = ncomp, use.mean = TRUE), dim(b)[1], dim(b)[2])))
  writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(outDir, paste0(name, ".json")))
  cat(name, "\n")
}

run("jackknife_age", cbind(age = d$age), 2)
run("jackknife_age_bmi", cbind(age = d$age, bmi = d$bmi), 3)
