# the test window's questions again, in r with standard packages, on the inputs python used (r/export.py)
#   Rscript r/check.R   (writes results/test/r/r_output.txt)
suppressMessages({library(forecast); library(MCS); library(sandwich); library(lmtest)})
.libPaths(Sys.getenv("R_LIBS_USER"))
d <- "results/test/r"
sink(file.path(d, "r_output.txt"), split = TRUE)
rd <- function(f) read.csv(file.path(d, f), check.names = FALSE)

cat("R", R.version.string, "| forecast", as.character(packageVersion("forecast")),
    "| MCS", as.character(packageVersion("MCS")), "| sandwich", as.character(packageVersion("sandwich")), "\n\n")

# dm: forecast::dm.test on losses (power 1, so d = loss a - loss b), bartlett with 7 lags (h = 8), one-sided "a better"
# also the same mean difference as a regression on a constant with newey-west errors (lag 7)
ask <- function(q, x, a, b) {
  t1 <- dm.test(x[[a]], x[[b]], alternative = "less", h = 8, power = 1, varestimator = "bartlett")
  dd <- x[[a]] - x[[b]]
  t2 <- coeftest(lm(dd ~ 1), vcov = NeweyWest(lm(dd ~ 1), lag = 7, prewhite = FALSE, adjust = FALSE))
  data.frame(question = q, a = a, b = b, days = length(dd), ratio = round(mean(x[[a]]) / mean(x[[b]]), 3),
             dm_stat = round(unname(t1$statistic), 3), dm_p = signif(t1$p.value, 3),
             nw_t = round(t2[1, 3], 3), nw_p_one_sided = signif(pnorm(t2[1, 3]), 3))
}
for (tag in c("locked", "drop")) {
  m <- rd(sprintf("pooled_mse_%s.csv", tag)); c <- rd(sprintf("pooled_crps_%s.csv", tag))
  r <- rbind(ask("Q1 mse", m, "LEAR", "yesterday"), ask("Q1 crps", c, "LEAR", "yesterday"),
             ask("Q2 crps", c, "regime 3", "LEAR"), ask("Q2 crps", c, "LEAR + regime", "LEAR"),
             ask("Q4 crps", c, "LEAR-X", "LEAR"), ask("Q4 mse", m, "LEAR-X", "LEAR"),
             ask("Q5 crps", c, "combination", "LEAR"), ask("Q5 mse", m, "combination", "LEAR"))
  cat("== pooled tests,", tag, "==\n"); print(r, row.names = FALSE); cat("\n")
}
cat("== Q3 mFRR (locked, mFRR only) ==\n")
print(ask("Q3 crps", rd("pooled_crps_mfrr.csv"), "regime 3", "LEAR"), row.names = FALSE)
b <- rd("battery_pooled.csv")
cat("\n== Q6 battery money (loss = 1 - share of perfect foresight, positive for dm.test) ==\n")
print(ask("Q6", data.frame(LEAR = 1 - b$LEAR, yesterday = 1 - b$yesterday), "LEAR", "yesterday"), row.names = FALSE)

# model confidence set, MCS package, Tmax statistic, 2000 block draws of 7 days, 10%
cat("\n== model confidence set (MCS::MCSprocedure, Tmax, B = 2000, k = 7, alpha 0.10), without aFRR down DK1 ==\n")
set.seed(1)
for (g in c("aFRR", "mFRR", "FCR-ND", "FCRDK1")) for (loss in c("crps", "mse")) {
  x <- rd(sprintf("group_%s_%s_drop.csv", g, loss))
  x <- x[, colSums(is.na(x)) == 0 & names(x) != "date", drop = FALSE]
  s <- capture.output(res <- MCSprocedure(as.matrix(x), alpha = 0.1, B = 2000, statistic = "Tmax", k = 7,
                                          verbose = FALSE))
  sh <- res@show   # every model with its mcs p-value; kept = p >= alpha
  kept <- rownames(sh)[sh[, "MCS p-Value"] >= 0.1]
  cat(sprintf("%-7s %-4s kept: %s\n", g, loss, paste(kept, collapse = ", ")))
}

# battery effect: fit to 30 apr 2026, newey-west errors (lag 7) for the battery coefficient, then test-window
# forecasts with and without it, dm on squared errors
cat("\n== Q7 battery effect: lm fit to 2026-04-30, Newey-West (lag 7) errors ==\n")
out <- NULL
for (p in c("FCR-N", "FCR-D_up", "FCR-D_down", "aFRR_up", "aFRR_down", "mFRR_up", "FCR")) {
  x <- rd(sprintf("reg_%s.csv", p)); x$date <- as.Date(x$date)
  fit <- x$date <= as.Date("2026-04-30"); tst <- x$date >= as.Date("2026-05-01") & x$date <= as.Date("2026-11-25")
  X <- x[, setdiff(names(x), c("date", "y", "const"))]
  X <- X[, sapply(X[fit, , drop = FALSE], sd) > 0, drop = FALSE]
  dat <- cbind(y = x$y, X)
  f1 <- lm(y ~ ., data = dat[fit, ])
  f0 <- lm(y ~ ., data = dat[fit, setdiff(names(dat), "log battery mw")])
  ct <- coeftest(f1, vcov = NeweyWest(f1, lag = 7, prewhite = FALSE))
  e1 <- dat$y[tst] - predict(f1, dat[tst, ]); e0 <- dat$y[tst] - predict(f0, dat[tst, ])
  t <- dm.test(e1, e0, alternative = "less", h = 8, power = 2, varestimator = "bartlett")
  k <- "`log battery mw`"
  out <- rbind(out, data.frame(product = p, battery_coef = round(ct[k, 1], 3), nw_se = round(ct[k, 2], 3),
                               nw_p = signif(ct[k, 4], 3), r2 = round(summary(f1)$r.squared, 3),
                               rmse_with = round(sqrt(mean(e1^2)), 3), rmse_without = round(sqrt(mean(e0^2)), 3),
                               dm_stat = round(unname(t$statistic), 3), dm_p = signif(t$p.value, 3)))
}
print(out, row.names = FALSE)

cat("\n== full summary(), FCR-D up, with Newey-West errors ==\n")
x <- rd("reg_FCR-D_up.csv"); x$date <- as.Date(x$date); fit <- x$date <= as.Date("2026-04-30")
X <- x[, setdiff(names(x), c("date", "y", "const"))]; X <- X[, sapply(X[fit, ], sd) > 0]
f1 <- lm(y ~ ., data = cbind(y = x$y, X)[fit, ])
print(coeftest(f1, vcov = NeweyWest(f1, lag = 7, prewhite = FALSE)))
cat("R-squared:", round(summary(f1)$r.squared, 3), " n:", nobs(f1), "\n")
sink()
