# Consensus OPLS-DA reference from the R ConsensusOPLS package (GPL; used as
# a black-box numerical reference only, no code read or ported). Inputs are
# synthetic: three blocks of different size and signal, two classes.
#
# The package normalises each block's polynomial kernel of order 1,
# X X' + 1, to unit Frobenius norm and weights it by a coefficient it calls
# RV, which it reports; chemo is given those weights (ConsensusWeight::Custom
# with kernel_offset = 1) so that everything downstream can be compared.
#
# Usage (from the chemo/ directory; ConsensusOPLS installed):
#   Rscript tests/reference/gen_consensus.R tests/data
suppressMessages({ library(ConsensusOPLS); library(jsonlite) })
args <- commandArgs(trailingOnly = TRUE)
outDir <- if (length(args) >= 1) args[1] else "tests/data"

set.seed(2024)
n <- 20
cls <- rep(c("A", "B"), each = n / 2)
y <- as.numeric(cls == "B")
o <- rnorm(n)
mk <- function(p, sig, orth) {
  x <- sapply(seq_len(p), function(j) 3 + sig * (j %% 3 == 0) * y + orth * (j %% 2 == 0) * o + rnorm(n))
  dimnames(x) <- list(paste0("s", seq_len(n)), paste0("v", seq_len(p)))
  x
}
raw <- list(b1 = mk(30, 1.5, 1.0), b2 = mk(12, 0.8, 2.0), b3 = mk(50, 0.3, 0.5))
blocks <- lapply(raw, scale)
Y <- cbind(A = 1 - y, B = y); rownames(Y) <- rownames(raw[[1]])

set.seed(12)
m <- ConsensusOPLS(data = blocks, Y = Y, maxPcomp = 1, maxOcomp = 2, modelType = "da", nperm = 0,
                   cvType = "nfold", nfold = n, kernelParams = list(type = "p", params = c(order = 1)),
                   mc.cores = 1, verbose = FALSE)
un <- function(v) unname(as.vector(v))
mat <- function(x) unname(as.matrix(x))
out <- list(
  blocks = lapply(raw, mat), classes = cls,
  nOcomp = m@nOcomp, rv = un(m@model$RV),
  normKernels = lapply(m@model$normKernels, mat),
  lambda = mat(m@model$koplsModel$lambda),
  contribution = mat(m@blockContribution),
  scores = mat(m@scores),
  R2X = un(m@R2X), R2Y = un(m@R2Y), Q2 = un(m@Q2), DQ2 = un(m@DQ2))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, matrix = "rowmajor"), file.path(outDir, "consensus.json"))
print(m)
