# LOWESS reference from R's stats::lowess (used as a black-box numerical
# reference only). Inputs are synthetic, with tied x values and an outlier;
# delta = 0 so every point is fitted exactly.
#
# Usage (from the chemo/ directory):
#   Rscript tests/reference/gen_qc.R tests/data
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
outDir <- if (length(args) >= 1) args[1] else "tests/data"

set.seed(3)
x <- c(1:12, 15, 15, 18:30)
y <- sin(x / 5) + rnorm(length(x), sd = 0.2)
y[7] <- 4
cases <- list(
  list(span = 0.4, iter = 3),
  list(span = 2 / 3, iter = 3),
  list(span = 0.3, iter = 0),
  list(span = 1, iter = 5)
)
out <- list(x = x, y = y, cases = lapply(cases, function(k) {
  f <- lowess(x, y, f = k$span, iter = k$iter, delta = 0)
  list(span = k$span, iter = k$iter, fit = f$y)
}))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(outDir, "lowess.json"))
