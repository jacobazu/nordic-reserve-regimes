# the paper's three figures in r (ggplot2), from the test window's results, to paper/r_fig_*.png
#   Rscript r/figures.R
.libPaths(Sys.getenv("R_LIBS_USER"))
suppressMessages({library(ggplot2); library(patchwork)})

BLUE <- "#2a78d6"; ORANGE <- "#eb6834"; GRAY <- "#a3a29b"; INK <- "#0b0b0b"; MUTED <- "#52514e"
REGIMES <- c("regime", "regime tvtp", "regime 3", "LEAR + regime")
kind <- function(m) ifelse(m == "LEAR", "LEAR", ifelse(m %in% REGIMES, "regime", "other"))
cols <- c(LEAR = BLUE, regime = ORANGE, other = GRAY)
th <- theme_minimal(base_size = 9) +
  theme(panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
        panel.grid.major.x = element_line(colour = "#f0efec"), axis.text = element_text(colour = MUTED),
        axis.title = element_text(colour = MUTED), strip.text = element_text(colour = INK, hjust = 0, size = 9),
        plot.caption = element_text(colour = MUTED, hjust = 0, size = 7.5), legend.position = "none",
        plot.background = element_rect(fill = "white", colour = NA), panel.spacing.x = unit(1.4, "lines"))

# 1. crps vs yesterday per group, filled = in the 10% model confidence set (without aFRR down DK1)
m <- read.csv("results/test/mcs_drop.csv", check.names = FALSE)
m <- m[m$loss == "crps", ]
lev <- with(m[m$group == "aFRR", ], model[order(-`mean vs yesterday`)])
m$model <- factor(m$model, levels = lev)
m$group <- factor(m$group, levels = c("aFRR", "mFRR", "FCR-N/D", "FCR DK1"))
m$kind <- kind(as.character(m$model))
m$fill <- ifelse(m$`in set`, m$kind, "none")
p1 <- ggplot(m, aes(`mean vs yesterday`, model)) +
  geom_vline(xintercept = 1, colour = "#dedcd5") +
  geom_point(aes(colour = kind, fill = fill), shape = 21, size = 2.6, stroke = 1.1) +
  scale_colour_manual(values = cols) + scale_fill_manual(values = c(cols, none = "white")) +
  facet_wrap(~group, nrow = 1, scales = "free_x") +
  labs(x = "CRPS vs yesterday (below 1 beats yesterday)", y = NULL,
       caption = "Filled: in the 10% model confidence set. aFRR without DK1 down (price near 0 in the test).") + th
ggsave("paper/r_fig_scores_test.png", p1, width = 9, height = 3.4, dpi = 200)

# 2. battery money, share of perfect foresight per area
b <- read.csv("results/test/battery.csv", check.names = FALSE)
b <- b[!b$model %in% c("perfect foresight", "day-ahead only"), ]
lev <- with(b[b$area == "DK1", ], model[order(`share of perfect foresight`)])
b$model <- factor(b$model, levels = lev)
b$area <- factor(b$area, levels = c("DK1", "DK2", "SE3", "SE4", "NO2"))
p2 <- ggplot(b, aes(`share of perfect foresight`, model, colour = kind(as.character(model)))) +
  geom_point(size = 2.6) + scale_colour_manual(values = cols) +
  facet_wrap(~area, nrow = 1) + scale_x_continuous(limits = c(.6, 1), breaks = c(.6, .8, 1)) +
  labs(x = "share of perfect foresight", y = NULL,
       caption = "1 MW / 2 MWh battery, test window 1 May to 25 Nov 2026. Day-ahead only earns 26-39%.") + th
ggsave("paper/r_fig_money_test.png", p2, width = 9, height = 3.4, dpi = 200)

# 3. fcr prices (monthly mean, SE3) above, swedish battery mw below
p <- read.csv(gzfile("data/panel.csv.gz"))
p <- p[p$area == "SE3" & p$product %in% c("FCR-N", "FCR-D up", "FCR-D down") & !is.na(p$price), ]
p$month <- as.Date(paste0(substr(p$date, 1, 7), "-01"))
mp <- aggregate(price ~ product + month, data = p, FUN = mean)
mp$panel <- "Nordic FCR capacity prices (SE3), EUR/MW per hour, monthly mean, log scale"
s <- read.csv("sources/battery_mw.csv")
s <- s[s$country == "SE" & s$measure == "battery prequalified FCR-D up", ]
s$date <- as.Date(s$date)
ends <- do.call(rbind, lapply(split(mp, mp$product), function(x) x[which.max(x$month), ]))
fc <- c("FCR-D up" = BLUE, "FCR-D down" = ORANGE, "FCR-N" = GRAY)
pa <- ggplot(mp, aes(month, price, colour = product)) +
  annotate("rect", xmin = as.Date("2026-05-01"), xmax = as.Date("2026-11-25"), ymin = 0, ymax = Inf,
           fill = "#f0efec") +
  annotate("text", x = as.Date("2026-05-10"), y = 250, label = "test", colour = MUTED, size = 2.8, hjust = 0) +
  geom_line(linewidth = .9) + scale_colour_manual(values = fc) + scale_y_log10() +
  geom_text(data = ends, aes(label = product), hjust = -0.1, size = 2.8, colour = MUTED,
            nudge_y = c(-0.06, 0.06, 0)[match(ends$product, c("FCR-D down", "FCR-D up", "FCR-N"))]) +
  coord_cartesian(xlim = as.Date(c("2021-01-01", "2027-03-01")), clip = "off") +
  labs(x = NULL, y = "EUR/MW per hour", title = "Nordic FCR capacity prices (SE3), EUR/MW per hour, monthly mean") + th +
  theme(plot.title = element_text(size = 9, colour = INK))
pb <- ggplot(s, aes(date, mw)) + geom_line(colour = BLUE, linewidth = .9) + geom_point(colour = BLUE, size = 2) +
  coord_cartesian(xlim = as.Date(c("2021-01-01", "2027-03-01")), clip = "off") +
  labs(x = NULL, y = "MW", title = "Swedish batteries prequalified for FCR-D up (TSO year-end figures)") + th +
  theme(plot.title = element_text(size = 9, colour = INK))
ggsave("paper/r_fig_batteries.png", pa / pb + plot_layout(heights = c(2, 1)), width = 7, height = 4.8, dpi = 200)
cat("written paper/r_fig_*.png\n")
