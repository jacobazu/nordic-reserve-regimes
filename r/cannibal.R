# cannibalisation figures from results/cannibal (python src/cannibal_fc.py first)
#   Rscript r/cannibal.R   (writes paper/r_fig_cannibal_*.png)
.libPaths(Sys.getenv("R_LIBS_USER"))
suppressMessages({library(ggplot2); library(patchwork)})
x <- read.csv("results/cannibal/monthly.csv"); x$month <- as.Date(x$month)
x$year <- factor(format(x$month, "%Y"))
x$product <- factor(x$product, c("FCR-D up", "FCR-D down", "FCR-N"))
th <- theme_minimal(base_size = 11) + theme(panel.grid.minor = element_blank(), legend.position = "bottom",
                                            panel.spacing.x = unit(1.2, "lines"))

# 1. the curve: monthly price against battery MW over MW bought
p1 <- ggplot(x, aes(battery...bought, price, colour = year)) +
  geom_vline(xintercept = c(0.5, 1), linetype = "dashed", colour = "grey60") +
  geom_point(size = 1.8) + facet_wrap(~product) +
  scale_x_log10(breaks = c(0.01, 0.1, 0.5, 1, 3), labels = c("1%", "10%", "50%", "100%", "300%")) +
  scale_y_log10() + scale_colour_viridis_d(end = 0.9) +
  labs(x = "battery MW prequalified / MW bought (log)", y = "EUR per MW and hour (log)", colour = NULL,
       title = "FCR prices against battery cover, monthly, Sweden (SE3)") + th
ggsave("paper/r_fig_cannibal_curve.png", p1, width = 9, height = 3.8, dpi = 200, bg = "white")

# 2. over time
pa <- ggplot(x, aes(month, price, colour = product)) + geom_line(linewidth = 0.8) + scale_y_log10() +
  geom_vline(xintercept = as.Date("2024-02-01"), linetype = "dashed", colour = "grey60") +
  labs(x = NULL, y = "EUR per MW and hour (log)", colour = NULL, title = "Price") + th
pb <- ggplot(x, aes(month, battery...bought, colour = product)) + geom_line(linewidth = 0.8) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "grey60") +
  scale_y_continuous(labels = function(v) paste0(v * 100, "%")) +
  labs(x = NULL, y = "battery MW / MW bought", colour = NULL, title = "Battery cover") + th
ggsave("paper/r_fig_cannibal_time.png", pa / pb + plot_layout(guides = "collect") & theme(legend.position = "bottom"),
       width = 8, height = 6, dpi = 200, bg = "white")

# 3. forecast test: rmse by horizon, per product
f <- read.csv("results/cannibal/forecasts.csv", check.names = FALSE)
ms <- c("no change", "drift", "battery, battery MW guessed", "battery, given battery MW")
lab <- c("no change", "trend", "batteries, MW guessed", "batteries, real MW")
s <- do.call(rbind, lapply(split(f, list(f$product, f$h)), function(g)
  data.frame(product = g$product[1], h = g$h[1], model = lab, rmse = sapply(ms, function(m) sqrt(mean((g[[m]] - g$real)^2))))))
s$model <- factor(s$model, lab); s$h <- factor(s$h, c(1, 3, 6))
s$product <- factor(s$product, levels(x$product))
p3 <- ggplot(s, aes(h, rmse, fill = model)) + geom_col(position = position_dodge(0.8), width = 0.75) +
  facet_wrap(~product) + scale_fill_manual(values = c("grey30", "grey65", "#e08a3c", "#b5452b")) +
  labs(x = "months ahead", y = "RMSE of the log price change", fill = NULL,
       title = "Forecasting monthly prices 1-6 months ahead, Feb 2025 to Oct 2026") + th
ggsave("paper/r_fig_cannibal_forecast.png", p3, width = 9, height = 3.8, dpi = 200, bg = "white")
cat("written\n")
