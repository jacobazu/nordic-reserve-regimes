# live test (RULES.md): BMT-X, XGBoost-X and the R network for day D, from the inputs src/live.py export wrote.
# fits are kept in state/R between runs and redone when the fit day changes or one is missing.
#   Rscript r/live.R D FITDAY series ...
.libPaths(Sys.getenv("R_LIBS_USER"))
suppressMessages(library(xgboost))
src <- "../dk1-price-forecasting/R"
source(file.path(src, "bmt.R"))   # bmt_select
source(file.path(src, "dnn.R"))   # dnn_fit
args <- commandArgs(trailingOnly = TRUE)
D <- as.Date(args[1]); fd <- as.Date(args[2]); want <- args[-(1:2)]
base <- Sys.getenv("LIVE_DRY", ".")
WINDOW <- 365
xgb_params <- list(objective = "reg:squarederror", learning_rate = 0.05, max_depth = 6, min_child_weight = 10,
                   subsample = 0.8, colsample_bytree = 0.8, nthread = 4)

long <- function(X, Y = NULL) {   # as r/round2.R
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

save_rows <- function(model, s, z) {
  d <- file.path(base, "live", "rows", model); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  write.csv(data.frame(date = D, hour = 0:23, z = z), file.path(d, paste0(s, ".csv")), row.names = FALSE)
}

dir.create(file.path(base, "state", "R"), recursive = TRUE, showWarnings = FALSE)
for (s in want) {
  D_ <- read.csv(gzfile(file.path(base, "live", "design", paste0(s, ".csv.gz"))), check.names = FALSE)
  D_$date <- as.Date(D_$date)
  ycol <- paste0("y_h", 0:23); xcol <- setdiff(names(D_), c("date", ycol))
  wdcol <- paste0("wd_", 1:6); pcol <- setdiff(xcol, paste0("wd_", 0:6))
  sf <- file.path(base, "state", "R", paste0(s, ".rds"))
  fit <- if (file.exists(sf)) readRDS(sf) else NULL
  if (is.null(fit) || fit$day != fd) {   # the same fit as r/round2.R
    tr <- D_$date >= fd - WINDOW & D_$date <= fd - 1 & complete.cases(D_[, ycol])
    X <- D_[tr, xcol]; mu <- colMeans(X, na.rm = TRUE); mu[is.na(mu)] <- 0
    for (c in xcol) X[[c]][is.na(X[[c]])] <- mu[[c]]
    Y <- as.matrix(D_[tr, ycol])
    bmt <- lapply(1:24, function(h) {
      sel <- bmt_select(Y[, h], as.matrix(X[, pcol]), as.matrix(X[, wdcol]))
      Z <- cbind(1, as.matrix(X[, wdcol]), as.matrix(X[, pcol])[, sel, drop = FALSE])
      b <- qr.coef(qr(Z), Y[, h]); b[is.na(b)] <- 0
      list(sel = sel, b = b)
    })
    L <- long(X, Y); fx <- setdiff(names(L), c("row", "y"))
    xg <- xgb.train(params = xgb_params, data = xgb.DMatrix(as.matrix(L[, fx]), label = L$y), nrounds = 500, verbose = 0)
    sdv <- apply(as.matrix(X), 2, sd); ok <- sdv > 1e-8
    Xs <- sweep(sweep(as.matrix(X)[, ok], 2, mu[ok]), 2, sdv[ok], "/")
    nets <- lapply(1:3, function(k) dnn_fit(Xs, Y, seed = as.integer(fd) * 10 + k))
    fit <- list(day = fd, mu = mu, bmt = bmt, xg = xgb.save.raw(xg), fx = fx, ok = ok, sdv = sdv, nets = nets)
    saveRDS(fit, sf)
    cat(s, "fit", format(fd), "\n")
  }
  i <- which(D_$date == D)
  x <- D_[i, xcol]
  for (c in xcol) if (is.na(x[[c]])) x[[c]] <- fit$mu[[c]]
  zb <- sapply(1:24, function(h) { b <- fit$bmt[[h]]; sum(c(1, unlist(x[wdcol]), unlist(x[pcol])[b$sel]) * b$b) })
  zx <- predict(xgb.load.raw(fit$xg), xgb.DMatrix(as.matrix(long(x)[, fit$fx])))
  xs <- pmax(pmin((as.matrix(x)[, fit$ok, drop = FALSE] - fit$mu[fit$ok]) / fit$sdv[fit$ok], 6), -6)
  zr <- rowMeans(sapply(fit$nets, function(f) f(xs)))
  save_rows("BMT-X", s, zb); save_rows("XGBoost-X", s, zx); save_rows("R network", s, zr)
  cat(s, "done\n")
}
