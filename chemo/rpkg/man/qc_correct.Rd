\name{qc_correct}
\alias{qc_correct}
\alias{batch_correct}
\alias{qc_rsd}
\alias{d_ratio}
\alias{blank_ratio}
\alias{missing_fraction}
\alias{filter_missing}
\alias{filter_blank}
\alias{print.chemo_qc}
\alias{plot.chemo_qc}
\title{QC-based drift and batch correction, QC metrics and feature filters}
\description{
For profiling data with rows as injections and columns as features.
\code{qc_correct} fits, per feature and batch, a robust LOWESS trend
(Cleveland 1979; the same smoother as \code{stats::lowess} with
\code{delta = 0}) or the median of the QC injections against injection
order, divides it out (or subtracts it) and puts back the feature's median
over all QC injections (QC-RLSC, Dunn et al. 2011). The trend is interpolated
linearly between QC injections and held constant before the first and after
the last QC of a batch, so samples should be bracketed by QCs. Batch offsets
are removed with the trend. A batch with fewer than \code{min_qc} observed QC
values for a feature gets the QC median; one with none is left unchanged
(see \code{fits}). Under multiplicative correction only positive QC values
are used.

\code{batch_correct} maps each batch's feature medians (over the
\code{reference} rows, all rows by default) to the median of the batch
medians, for designs without QC injections.

\code{qc_rsd} is the relative standard deviation in percent over the QC rows;
\code{d_ratio} the standard deviation over the QC rows divided by that over
the study samples, in percent (Broadhurst et al. 2018). \code{blank_ratio}
is a feature's median over the samples divided by its mean over the blanks,
with values missing in a blank counted as zero (infinite when absent from
every blank). \code{missing_fraction} gives the fraction missing per feature
and group; \code{filter_missing} keeps features observed in at least
\code{min_present} of the rows of at least one group (the 80\% rule, Bijlsma
et al. 2006); \code{filter_blank} keeps features with a blank ratio of at
least \code{min_ratio}.
}
\usage{
qc_correct(x, order, qc, batch = NULL, method = c("lowess", "median"),
           span = 0.75, iterations = 3L,
           correction = c("multiplicative", "additive"), min_qc = 5L)
\method{plot}{chemo_qc}(x, type = c("feature", "rsd"), feature = 1L, ...)
batch_correct(x, batch, reference = NULL,
              correction = c("multiplicative", "additive"))
qc_rsd(x, qc)
d_ratio(x, qc, samples = NULL)
blank_ratio(x, blank, samples = NULL)
missing_fraction(x, group, zero_is_missing = FALSE)
filter_missing(x, group, min_present = 0.8, zero_is_missing = FALSE)
filter_blank(x, blank, samples = NULL, min_ratio = 3)
}
\arguments{
  \item{x}{A numeric matrix or data frame, injections in rows; \code{NA} is
    missing. For \code{plot}, a \code{qc_correct} result.}
  \item{order}{Injection order of each row.}
  \item{qc, blank, samples, reference}{Rows, as a logical vector or row
    indices. \code{samples} defaults to the rows that are not QC (or not
    blank).}
  \item{batch, group}{Labels, one per row.}
  \item{method}{The trend: \code{"lowess"}, or \code{"median"} for batch
    correction only.}
  \item{span, iterations}{LOWESS span (fraction of the batch's QC values in
    each local fit) and number of robustness iterations.}
  \item{correction}{\code{"multiplicative"} for intensities,
    \code{"additive"} for log-transformed data.}
  \item{min_qc}{Fewest observed QC values for a LOWESS trend.}
  \item{type, feature}{\code{"feature"}: one feature (number or name)
    against injection order before and after correction, with the trend;
    \code{"rsd"}: QC RSD before against after.}
  \item{zero_is_missing}{Count zeros as missing.}
  \item{min_present, min_ratio}{Filter thresholds.}
  \item{...}{Passed to \code{plot}.}
}
\value{
\code{qc_correct}: a \code{chemo_qc} list with the corrected matrix
\code{x}, the \code{trend} at every injection (\code{NA} where uncorrected),
the per-feature \code{reference}, \code{fits} (batches x features:
\code{"lowess"}, \code{"median"} or \code{"none"}), the inputs, and QC RSD
\code{rsd_before} and \code{rsd_after}. \code{batch_correct}: the corrected
matrix. The metrics: one value per feature; \code{missing_fraction}: a
features x groups matrix. The filters: a logical vector over the columns, for
\code{x[, keep]}.
}
\references{
Cleveland WS (1979). Robust locally weighted regression and smoothing
scatterplots. Journal of the American Statistical Association 74, 829-836.

Dunn WB et al. (2011). Procedures for large-scale metabolic profiling of
serum and plasma using gas chromatography and liquid chromatography coupled
to mass spectrometry. Nature Protocols 6, 1060-1083.

Broadhurst D et al. (2018). Guidelines and considerations for the use of
system suitability and quality control samples in mass spectrometry assays
applied in untargeted clinical metabolomic studies. Metabolomics 14, 72.

Bijlsma S et al. (2006). Large-scale human metabolomics studies: a strategy
for data (pre-) processing and validation. Analytical Chemistry 78, 567-574.
}
\examples{
set.seed(1)
n <- 40
order <- 1:n
qc <- order \%\% 5 == 1 | order == n
batch <- rep(1:2, each = 20)
x <- matrix(rlnorm(n * 3, 7, 0.3), n, 3)
x[qc, ] <- exp(7)
x <- x * ifelse(batch == 1, 1, 0.7) * (1 + 0.02 * ((order - 1) \%\% 20))
r <- qc_correct(x, order, qc, batch)
r
plot(r)
summary(r$rsd_after)
keep <- filter_missing(r$x, ifelse(qc, "QC", "sample"))
}
