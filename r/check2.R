# round 2's questions again in r, on the inputs python used (r/export2.py)
#   Rscript r/check2.R   (writes results/round2/r/r_output.txt)
.libPaths(Sys.getenv("R_LIBS_USER"))
suppressMessages({library(sandwich); library(lmtest)})
d <- "results/round2/r"
sink(file.path(d, "r_output.txt"), split = TRUE)
rd <- function(f) read.csv(file.path(d, f), check.names = FALSE)
cat("R", R.version.string, "| sandwich", as.character(packageVersion("sandwich")), "\n\n")

# mean loss difference on a constant, newey-west errors, one-sided "a better"
ask <- function(q, x, a, b, lag = 7) {
  dd <- x[[a]] - x[[b]]; ok <- is.finite(dd); dd <- dd[ok]
  f <- lm(dd ~ 1)
  t <- coeftest(f, vcov = NeweyWest(f, lag = lag, prewhite = FALSE, adjust = FALSE))
  data.frame(question = q, a = a, b = b, days = length(dd), ratio = signif(mean(x[[a]][ok]) / mean(x[[b]][ok]), 4),
             nw_t = round(t[1, 3], 3), p = signif(pnorm(t[1, 3]), 3))
}
cand <- c("BMT-X", "XGBoost-X", "R network", "PyTorch network", "PyTorch warm start", "PyTorch distribution",
          "Chronos-2")
for (tag in c("drop", "locked")) for (loss in c("crps", "mse")) {
  x <- rd(sprintf("pooled_%s_%s.csv", loss, tag))
  r <- do.call(rbind, lapply(cand, function(a) ask("R2-Q1", x, a, "LEAR")))
  r$p_holm <- signif(p.adjust(r$p, "holm"), 3)   # holm over the daily candidates; tabpfn below on its own days
  r <- rbind(r, cbind(ask("R2-Q2", x, "all models", "combination"), p_holm = NA),
             cbind(ask("check", x, "all models, no jsu", "combination"), p_holm = NA),
             cbind(ask("check", x, "Chronos-2 prices only", "LEAR"), p_holm = NA),
             cbind(ask("check", x, "Timestral", "LEAR"), p_holm = NA))
  cat("==", loss, tag, "==\n"); print(r, row.names = FALSE); cat("\n")
}
cat("== TabPFN, every 7th day, newey-west lag 1, without aFRR down DK1 ==\n")
for (loss in c("crps", "mse")) print(ask(paste("R2-Q1", loss), rd(sprintf("tabpfn_%s.csv", loss)), "TabPFN", "LEAR", 1),
                                     row.names = FALSE)
sink()
