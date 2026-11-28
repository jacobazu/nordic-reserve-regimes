# round 2 (RULES.md), r part: BMT-X, XGBoost-X and the R network on the 30 reserve series, refit on the fit days,
# a forecast every day. the model code is sourced from dk1-price-forecasting, not copied.
#   python src/round2.py export   (first)
#   Rscript r/round2.R [series ...]
.libPaths(Sys.getenv("R_LIBS_USER"))
suppressMessages(library(xgboost))
src <- "../dk1-price-forecasting/R"
source(file.path(src, "bmt.R"))   # bmt_select
source(file.path(src, "dnn.R"))   # dnn_fit
args <- commandArgs(trailingOnly = TRUE)

START <- as.Date("2026-04-03"); END <- as.Date("2026-11-25"); WINDOW <- 365
FITS <- as.Date(c("2026-04-03", "2026-05-01", "2026-07-01", "2026-10-01"))
OUT <- file.path("results", Sys.getenv("R2_DIR", "round2"))
if (nzchar(Sys.getenv("R2_SMOKE"))) {   # one exploration day to see that it runs
  START <- END <- as.Date(Sys.getenv("R2_SMOKE")); FITS <- START; OUT <- "results/round2_smoke"
}
xgb_params <- list(objective = "reg:squarederror", learning_rate = 0.05, max_depth = 6, min_child_weight = 10,
                   subsample = 0.8, colsample_bytree = 0.8, nthread = 4)

save_rows <- function(model, s, rows) {
  d <- file.path(OUT, "raw", model); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  write.csv(do.call(rbind, rows), gzfile(file.path(d, paste0(s, ".csv.gz"))), row.names = FALSE)
}

# xgboost: one row per day and hour
long <- function(X, Y = NULL) {
  n <- nrow(X); has_oth <- "oth_h0" %in% names(X)
  out <- do.call(rbind, lapply(0:23, function(h) {
    d1 <- as.matrix(X[, paste0("d1_h", 0:23)])
    r <- data.frame(row = seq_len(n), hour = h, dow = max.col(as.matrix(X[, paste0("wd_", 0:6)])),
                    p_d1 = X[[paste0("d1_h", h)]], p_d2 = X[[paste0("d2_h", h)]], p_d7 = X[[paste0("d7_h", h)]],
                    d1_mean = rowMeans(d1), d1_min = apply(d1, 1, min), d1_max = apply(d1, 1, max), d1_h23 = d1[, 24],
                    dem = X[[paste0("dem_h", h)]], da = X[[paste0("da_h", h)]],
                    da_mean = rowMeans(as.matrix(X[, paste0("da_h", 0:23)])), da_spread = X$da_spread)
    if (has_oth) { r$oth <- X[[paste0("oth_h", h)]]; r$oth_mean <- rowMeans(as.matrix(X[, paste0("oth_h", 0:23)])) }
    if (!is.null(Y)) r$y <- Y[, h + 1]
    r
  }))
  out[order(out$row, out$hour), ]
}

files <- list.files(file.path(OUT, "design"), full.names = TRUE)   # the same inputs for both
for (f in files) {
  s <- sub("\\.csv\\.gz$", "", basename(f))
  if (length(args) && !(s %in% args)) next
  if (all(file.exists(file.path(OUT, "raw", c("BMT-X", "XGBoost-X", "R network"), paste0(s, ".csv.gz"))))) next   # done before
  D <- read.csv(gzfile(f), check.names = FALSE); D$date <- as.Date(D$date)
  ycol <- paste0("y_h", 0:23); xcol <- setdiff(names(D), c("date", ycol))
  wdcol <- paste0("wd_", 1:6)   # monday baseline
  pcol <- setdiff(xcol, paste0("wd_", 0:6))
  rows <- list(bmt = list(), xgb = list(), rnet = list()); chosen <- list()
  fit <- NULL
  for (d in seq(START, END, by = "day")) {
    d <- as.Date(d, origin = "1970-01-01")
    i <- which(D$date == d); if (!length(i)) next
    fd <- max(FITS[FITS <= d])
    if (is.null(fit) || fit$day != fd) {
      tr <- D$date >= fd - WINDOW & D$date <= fd - 1
      tr <- tr & complete.cases(D[, ycol])
      X <- D[tr, xcol]; mu <- colMeans(X, na.rm = TRUE); mu[is.na(mu)] <- 0
      for (c in xcol) X[[c]][is.na(X[[c]])] <- mu[[c]]
      Y <- as.matrix(D[tr, ycol])
      # bmt-x: one selection per hour, weekday as controls
      bmt <- lapply(1:24, function(h) {
        sel <- bmt_select(Y[, h], as.matrix(X[, pcol]), as.matrix(X[, wdcol]))
        Z <- cbind(1, as.matrix(X[, wdcol]), as.matrix(X[, pcol])[, sel, drop = FALSE])
        b <- qr.coef(qr(Z), Y[, h]); b[is.na(b)] <- 0
        list(sel = sel, b = b)
      })
      # xgboost
      L <- long(X, Y); fx <- setdiff(names(L), c("row", "y"))
      xg <- xgb.train(params = xgb_params, data = xgb.DMatrix(as.matrix(L[, fx]), label = L$y), nrounds = 500,
                      verbose = 0)
      # r network, 3 seeds
      sdv <- apply(as.matrix(X), 2, sd); ok <- sdv > 1e-8
      Xs <- sweep(sweep(as.matrix(X)[, ok], 2, mu[ok]), 2, sdv[ok], "/")
      nets <- lapply(1:3, function(k) dnn_fit(Xs, Y, seed = as.integer(fd) * 10 + k))
      # which inputs bmt kept, per hour: a result of its own
      chosen[[length(chosen) + 1]] <- do.call(rbind, lapply(1:24, function(h)
        data.frame(series = s, fit_day = fd, hour = h - 1, input = pcol[bmt[[h]]$sel]))) 
      fit <- list(day = fd, mu = mu, bmt = bmt, xg = xg, fx = fx, ok = ok, sdv = sdv, nets = nets)
      cat(s, "fit", format(fd), "\n")
    }
    x <- D[i, xcol]
    for (c in xcol) if (is.na(x[[c]])) x[[c]] <- fit$mu[[c]]
    zb <- sapply(1:24, function(h) {
      b <- fit$bmt[[h]]
      sum(c(1, unlist(x[wdcol]), unlist(x[pcol])[b$sel]) * b$b)
    })
    zx <- predict(fit$xg, xgb.DMatrix(as.matrix(long(x)[, fit$fx])))
    xs <- pmax(pmin((as.matrix(x)[, fit$ok, drop = FALSE] - fit$mu[fit$ok]) / fit$sdv[fit$ok], 6), -6)
    zr <- rowMeans(sapply(fit$nets, function(f) f(xs)))
    mk <- function(z) setNames(data.frame(d, t(z)), c("date", paste0("z", 0:23)))
    rows$bmt[[length(rows$bmt) + 1]] <- mk(zb)
    rows$xgb[[length(rows$xgb) + 1]] <- mk(zx)
    rows$rnet[[length(rows$rnet) + 1]] <- mk(zr)
  }
  dir.create(file.path(OUT, "bmt_selected"), recursive = TRUE, showWarnings = FALSE)
  write.csv(do.call(rbind, chosen), file.path(OUT, "bmt_selected", paste0(s, ".csv")), row.names = FALSE)
  save_rows("BMT-X", s, rows$bmt); save_rows("XGBoost-X", s, rows$xgb); save_rows("R network", s, rows$rnet)
  cat(s, "done\n")
}
