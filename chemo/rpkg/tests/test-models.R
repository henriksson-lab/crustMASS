# Interface tests: formulas, multilevel and paired designs, prediction,
`%or%` <- function(a, b) if (is.null(a)) b else a
# validation, missing values, errors and saving.
library(chemo)

check <- function(what, ok) {
  if (!isTRUE(ok)) stop("failed: ", what)
  cat("ok ", what, "\n")
}
near <- function(a, b, tol = 1e-9) isTRUE(max(abs(unname(a) - unname(b))) <= tol)

set.seed(1)
n <- 40; p <- 12
t1 <- rnorm(n)
x <- outer(t1, rnorm(p)) + matrix(rnorm(n * p, sd = 0.5), n, p)
colnames(x) <- paste0("v", 1:p)
rownames(x) <- paste0("s", 1:n)
y <- t1 + rnorm(n, sd = 0.2)
cls <- factor(ifelse(t1 > 0, "hi", "lo"), levels = c("lo", "hi"))

# --- regression and formula interface
m <- opls(x, y, ortho = 1)
check("OPLS has one predictive and one orthogonal component", m$n_pred == 1 && m$n_ortho == 1)
check("variable names carried", identical(rownames(m$loadings), colnames(x)))
d <- data.frame(y = y, x)
mf <- opls(y ~ ., d, ortho = 1)
check("formula and matrix fits agree", near(mf$scores, m$scores))
check("predict on training data equals fitted", near(predict(m, x), m$fitted, 1e-8))
check("coef has an intercept row", nrow(coef(m)) == p + 1)
check("CV-ANOVA reported", nrow(cv_anova(m)) == 1 && cv_anova(m)$p < 0.05)
check("VIP table", nrow(vip(m)) == p)
check("S-plot correlations within [-1, 1]", all(abs(s_plot(m)$p_corr) <= 1 + 1e-12))
dg <- diagnostics(m)
check("diagnostics", nrow(dg) == n && attr(dg, "t2_limit") > 0)
jk <- jackknife(m, "coefficients_original")
check("jack-knife intervals bracket the estimate", all(jk$lower <= jk$estimate & jk$estimate <= jk$upper))
check("jack-knife segments", jk$segments == 7)

# --- PLS-DA / OPLS-DA
da <- opls(x, cls, ortho = 1)
check("OPLS-DA classes in level order", identical(da$classes, c("lo", "hi")))
pc <- predict(da, x, type = "class")
check("OPLS-DA classifies training data", mean(pc == as.character(cls)) > 0.9)
pl <- pls(x, cls, ncomp = 2)
check("PLS-DA two components", ncol(pl$scores) == 2)
three <- factor(cut(t1, 3, labels = c("a", "b", "c")))
m3 <- opls(x, three, ortho = 1)
check("three classes give two predictive components", m3$n_pred == 2)
pt <- permutation_test(da, n = 19, seed = 3)
check("permutation test", length(pt$perm_q2) == 19 && pt$p_q2 <= 0.05 + 1e-12)
pt3 <- permutation_test(m3, n = 5)
check("permutation test for three classes", length(pt3$perm_r2y) == 5)

# --- custom cross-validation segments and no cross-validation
seg <- rep(1:5, length.out = n)
mc <- opls(x, y, ortho = 1, cv = seg)
check("custom segments", is.finite(mc$q2))
m0 <- opls(x, y, ortho = 1, cv = 0)
check("no cross-validation gives no Q2", is.null(m0$q2))

# --- missing values
xm <- x
xm[cbind(1:8, c(1, 3, 5, 7, 9, 11, 2, 4))] <- NA
mm <- opls(xm, y, ortho = 1)
check("missing values allowed in X", all(is.finite(mm$scores)))
pm <- pca(xm, ncomp = 2)
check("PCA with missing values", all(is.finite(pm$scores)))

# --- errors become R errors
e <- tryCatch(opls(x, y, scaling = "bogus"), error = function(e) conditionMessage(e))
check("unknown scaling is an R error", grepl("unknown scaling", e))
e <- tryCatch(opls(x[1:5, ], y, ortho = 1), error = function(e) conditionMessage(e))
check("row mismatch is an R error", is.character(e))
xi <- x; xi[1, 1] <- Inf
e <- tryCatch(pca(xi), error = function(e) conditionMessage(e))
check("infinite values are an R error", is.character(e))

# --- multilevel: crossover design, effect within subjects
ns <- 15
subj <- rep(sprintf("p%02d", 1:ns), each = 2)
trt <- factor(rep(c("placebo", "drug"), ns), levels = c("placebo", "drug"))
base <- matrix(rnorm(ns * p, sd = 3), ns, p)[rep(1:ns, each = 2), ]
effect <- outer(ifelse(trt == "drug", 0.5, -0.5), c(rep(1, 3), rep(0, p - 3)))
xl <- base + effect + matrix(rnorm(2 * ns * p, sd = 0.3), 2 * ns, p)
colnames(xl) <- paste0("m", 1:p)
ml <- opls(xl, trt, subject = subj, ortho = 0)
check("multilevel OPLS-DA keeps subjects", length(ml$subjects) == ns)
plain <- opls(xl, trt, ortho = 0)
check("multilevel finds the within-subject effect", ml$q2 > 0.5 && ml$q2 > plain$q2 + 0.2)
dl <- data.frame(trt = trt, subj = subj, xl)
mlf <- opls(trt ~ . | subj, dl, ortho = 0)
check("formula with | subject", near(mlf$scores, ml$scores))
mlp <- pls(trt ~ . | subj, dl, ncomp = 1)
check("multilevel PLS-DA", mlp$kind == "multilevel-plsda")
w <- within_subjects(xl, subj)
check("within-subject matrix has zero subject means", near(rowsum(w, subj), 0, 1e-10))
pml <- predict(ml, xl, subject = subj, type = "class")
check("multilevel prediction", mean(pml == as.character(trt)) > 0.9)
ptm <- permutation_test(ml, n = 9)
check("multilevel permutation test", length(ptm$perm_q2) == 9)

# --- OPLS-EP
before <- xl[trt == "placebo", ]
after <- xl[trt == "drug", ]
ep <- opls_ep(before, after, ortho = 0)
dd <- paired_differences(xl, subject = subj, condition = trt)
ep2 <- opls_ep(dd, ortho = 0)
check("paired differences from long data", near(dd, after - before))
check("OPLS-EP from both inputs", near(ep$scores, ep2$scores))
tstat <- apply(after - before, 2, function(v) mean(v) / sd(v))
cw <- cor(ep$weights[, 1], tstat)
check("OPLS-EP weights follow paired t statistics", abs(cw) > 0.999)
pte <- permutation_test(ep, n = 9)
check("OPLS-EP sign-flip test", length(pte$similarity) == 9)

# --- O2PLS and multiblock PLS
yb <- cbind(a = t1 + rnorm(n, sd = 0.3), b = -t1 + rnorm(n, sd = 0.3))
o2 <- o2pls(x, yb, joint = 1, x_ortho = 1)
check("O2PLS", is.finite(o2$r2y) && nrow(predict(o2, x)) == n)
mb <- mbpls(list(A = x[, 1:6], B = x[, 7:12]), y, ncomp = 2)
check("multiblock importance named", identical(names(mb$block_importance), c("A", "B")))
check("multiblock predicts from a block list",
      near(predict(mb, list(x[, 1:6], x[, 7:12])), predict(mb, x)))

# --- saving
for (model in list(m, da, m3, ml, ep, pm, o2, mb)) {
  j <- model_to_json(model)
  back <- model_from_json(j)
  check(paste("JSON roundtrip of", model$kind), near(back$scores %or% back$x_scores, model$scores %or% model$x_scores, 0))
  newx <- if (model$kind == "mbpls") x else if (model$kind %in% c("ep")) dd else if (model$kind == "multilevel-oplsda") xl else if (model$kind == "pca") xm else x
  if (model$kind == "multilevel-oplsda") {
    a <- predict(model, newx, subject = subj); b <- predict(back, newx, subject = subj)
  } else {
    a <- predict(model, newx); b <- predict(back, newx)
  }
  check(paste("predictions after JSON roundtrip of", model$kind), identical(a, b))
}
f <- tempfile(fileext = ".rds")
saveRDS(da, f)
da2 <- readRDS(f)
check("saveRDS roundtrip", identical(predict(da2, x, type = "class"), predict(da, x, type = "class")))
back <- model_from_json(model_to_json(da))
pb <- permutation_test(back, n = 5, x = x, y = cls)
check("permutation test of a loaded model with data given", length(pb$perm_q2) == 5)

# --- two-class DA: the single response column is the second class
check("two-class coefficients named by class", identical(colnames(da$coefficients), "hi"))
check("two-class response classes", identical(da$response_classes, "hi"))
check("three-class coefficients named by class", identical(colnames(m3$coefficients), c("a", "b", "c")))
check("multiblock permutation test", length(permutation_test(mb, n = 5)$perm_q2) == 5)

# --- selectivity ratio and sMC
p1 <- pls(x, y, ncomp = 1)
sr <- selectivity_ratio(p1)
xs <- scale(x)
r2 <- apply(xs, 2, function(v) cor(v, p1$scores[, 1])^2)
check("one-component SR = r2 / (1 - r2)", near(sr$sr, r2 / (1 - r2), 1e-8))
check("SR sums of squares add up", near(sr$explained + sr$residual, colSums(xs^2), 1e-8))
check("SR rows named by variable", identical(rownames(sr), colnames(x)))
sm <- smc(m)
check("sMC p-values", all(sm$p >= 0 & sm$p <= 1) && min(sm$p) < 1e-6)
check("SR of OPLS-DA by class name", near(selectivity_ratio(da, "hi")$sr, selectivity_ratio(da, 1)$sr, 0))
e <- tryCatch(selectivity_ratio(da, "lo"), error = function(e) conditionMessage(e))
check("unknown response is an error", grepl("unknown response", e))
check("SR of a multiblock model", nrow(selectivity_ratio(mb)) == p)

# --- consensus OPLS-DA
cb <- list(A = x[, 1:4], B = x[, 5:12], C = matrix(rnorm(n * 5), n, 5))
co <- consensus_opls(cb, cls, ortho = 1)
check("consensus OPLS-DA", co$kind == "consensusda" && co$n_pred == 1 && co$n_ortho == 1)
check("block contributions sum to one", near(colSums(co$contribution), 1, 1e-12))
check("noise block contributes least", which.min(co$contribution[, 1]) == 3)
check("RV weights by default", near(co$block_weights, co$rv, 0) && identical(names(co$rv), names(cb)))
check("block loadings per block", identical(dim(co$block_loadings$B), c(8L, 2L)))
check("consensus predicts from blocks", near(predict(co, cb), co$fitted, 1e-8))
check("consensus classifies", mean(predict(co, cb, type = "class") == as.character(cls)) > 0.9)
pc <- permutation_test(co, n = 9, seed = 2)
check("consensus permutation test", length(pc$perm_q2) == 9 && pc$p_q2 <= 0.1 + 1e-12)
ce <- consensus_opls(cb, cls, ortho = 1, weight = "equal", kernel_offset = 1)
check("equal weights", near(ce$block_weights, 1, 0))
cw <- consensus_opls(cb, cls, ortho = 1, weight = c(1, 2, 0.5))
check("given weights", near(cw$block_weights, c(1, 2, 0.5), 0))
e <- tryCatch(consensus_opls(cb, cls, weight = c(1, 2)), error = function(e) conditionMessage(e))
check("wrong number of weights is an error", grepl("one weight per block", e))
cr <- consensus_opls(cb, y, ortho = 1)
check("consensus OPLS regression", cr$kind == "consensus" && cr$q2 > 0.5)
check("SR of a consensus model", nrow(selectivity_ratio(cr)) == 17)
cb2 <- model_from_json(model_to_json(co))
check("consensus JSON roundtrip", identical(predict(cb2, cb), predict(co, cb)))

# --- plots (drawn to a null device; checks that every type runs)
grDevices::pdf(NULL)
for (model in list(m, da, m3, pl, pm, ml, ep, co, cr, mb))
  for (type in c("overview", "scores", "loadings", if (model$kind != "pca") "vip", "summary", "diagnostics")) {
    r <- tryCatch({ plot(model, type); TRUE }, error = function(e) conditionMessage(e))
    check(paste("plot", type, "of", model$kind), isTRUE(r))
  }
check("S-plot", isTRUE(tryCatch({ plot(m, "splot"); TRUE }, error = function(e) FALSE)))
check("predicted plot", isTRUE(tryCatch({ plot(m, "predicted"); plot(p1, "predicted"); TRUE },
                                        error = function(e) FALSE)))
check("coefficient plot", isTRUE(tryCatch({ plot(da, "coefficients"); TRUE }, error = function(e) FALSE)))
check("contribution plots", isTRUE(tryCatch({ plot(co, "contribution"); plot(mb, "contribution"); TRUE },
                                            error = function(e) FALSE)))
check("single-component score plot", isTRUE(tryCatch({ plot(pl, "scores", comp = 1); TRUE },
                                                    error = function(e) FALSE)))
check("O2PLS summary plot", isTRUE(tryCatch({ plot(o2, "summary"); TRUE }, error = function(e) FALSE)))
check("permutation plot", isTRUE(tryCatch({ plot(pt); TRUE }, error = function(e) FALSE)))
check("importance plots", isTRUE(tryCatch({ plot(sr); plot(sm); TRUE }, error = function(e) FALSE)))
e <- tryCatch(plot(pm, "splot"), error = function(e) conditionMessage(e))
check("S-plot of PCA is an error", grepl("OPLS", e))
e <- tryCatch(plot(da, "predicted"), error = function(e) conditionMessage(e))
check("predicted plot of DA is an error", is.character(e))
invisible(grDevices::dev.off())
