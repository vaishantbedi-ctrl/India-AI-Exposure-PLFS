# ==============================================================================
# 04_figures.R
# Generates three 300-DPI publication-quality figures from output/tables/
# using base R graphics (zero external package dependencies).
# ==============================================================================

t1 <- read.csv("output/tables/table1_summary_stats.csv", stringsAsFactors = FALSE)
t2 <- read.csv("output/tables/table2_exposure_by_group.csv", stringsAsFactors = FALSE)
t4 <- read.csv("output/tables/table4_heterogeneity_robustness.csv", stringsAsFactors = FALSE)

dir.create("output/figures", recursive = TRUE, showWarnings = FALSE)

navy   <- "#16365C"
teal   <- "#2B7A78"
coral  <- "#D95F43"
amber  <- "#D99B26"
slate  <- "#6B7280"
lgray  <- "#E5E7EB"

# ==============================================================================
# FIGURE 1: High GenAI Exposure Share (%) by Education and Urban x Gender
# ==============================================================================
png("output/figures/fig1_exposure_by_demographics.png", width = 3200, height = 1750, res = 300)
par(mfrow = c(1, 2), mar = c(4.8, 10.5, 3.6, 2.5), oma = c(2.6, 0.4, 2.4, 0.8),
    bg = "white", col.axis = "#222222", col.lab = "#222222", family = "sans")

# Panel A: Education
edu <- t2[t2$Dimension == "Education", ]
edu_order <- c("Not Literate", "Up to Primary", "Middle / Secondary",
               "Higher Sec / Diploma", "Graduate & Above")
edu <- edu[match(edu_order, edu$Category), ]
edu <- edu[!is.na(edu$Category), ]

bp1 <- barplot(edu$High_Exposure_Pct, names.arg = edu$Category, horiz = TRUE,
               las = 1, col = c(slate, slate, teal, teal, navy), border = NA,
               xlim = c(0, 34),
               xlab = "Share in High-Exposure Occupations (%)",
               main = "A. By Educational Attainment", cex.names = 0.88, cex.main = 1.05)
grid(nx = NULL, ny = NA, col = lgray, lty = 1)
barplot(edu$High_Exposure_Pct, horiz = TRUE, add = TRUE, axes = FALSE, axisnames = FALSE,
        col = c(slate, slate, teal, teal, navy), border = NA)
text(edu$High_Exposure_Pct + 0.8, bp1, labels = sprintf("%.1f%%", edu$High_Exposure_Pct),
     pos = 4, cex = 0.86, font = 2, col = "#111111", xpd = TRUE)

# Panel B: Urban x Gender
ug <- t2[t2$Dimension == "Urban x Gender", ]
ug <- ug[order(ug$High_Exposure_Pct), ]
cols_ug <- ifelse(grepl("Urban", ug$Category),
                  ifelse(grepl("Female", ug$Category), coral, navy),
                  ifelse(grepl("Female", ug$Category), amber, slate))

bp2 <- barplot(ug$High_Exposure_Pct, names.arg = ug$Category, horiz = TRUE,
               las = 1, col = cols_ug, border = NA,
               xlim = c(0, 18.5),
               xlab = "Share in High-Exposure Occupations (%)",
               main = "B. By Sector (Urban/Rural) and Gender", cex.names = 0.88, cex.main = 1.05)
grid(nx = NULL, ny = NA, col = lgray, lty = 1)
barplot(ug$High_Exposure_Pct, horiz = TRUE, add = TRUE, axes = FALSE, axisnames = FALSE,
        col = cols_ug, border = NA)
text(ug$High_Exposure_Pct + 0.45, bp2, labels = sprintf("%.1f%%", ug$High_Exposure_Pct),
     pos = 4, cex = 0.86, font = 2, col = "#111111", xpd = TRUE)

mtext("Generative AI Occupational Exposure Across India's Workforce (PLFS 2023-24)",
      outer = TRUE, side = 3, line = 0.5, cex = 1.25, font = 2, col = navy)
mtext("Source: Author's weighted estimates using MoSPI PLFS 2023-24 (N = 157,790 workers, age 15-64; 445.3M weighted) merged with ILO (2025) ISCO-08 task scores.\nHigh exposure defined as 3-digit occupation mean score >= 0.40.",
      outer = TRUE, side = 1, line = 1.1, cex = 0.72, col = "#555555", adj = 0.02)
dev.off()

# ==============================================================================
# FIGURE 2: Top Indian States & Bengaluru Urban GenAI Exposure Benchmark
# ==============================================================================
st <- t2[t2$Dimension == "Major States", ]
st <- st[order(st$High_Exposure_Pct, decreasing = TRUE), ]
top_st <- head(st, 12)
blr <- t2[t2$Dimension == "Bengaluru Benchmark" & t2$Category == "Bengaluru Urban", ]
all_ind_mean <- t1$High_Exposure_Share_Pct[t1$Group == "All Workers (15-64)"][1]

plot_df <- rbind(
  data.frame(Category = "Bengaluru Urban (District)", High_Exposure_Pct = blr$High_Exposure_Pct[1], is_blr = TRUE),
  data.frame(Category = top_st$Category, High_Exposure_Pct = top_st$High_Exposure_Pct, is_blr = FALSE)
)
plot_df <- plot_df[order(plot_df$High_Exposure_Pct), ]

png("output/figures/fig2_states_and_bengaluru_exposure.png", width = 2850, height = 1850, res = 300)
par(mar = c(5.8, 12.2, 4.2, 3.0), bg = "white", col.axis = "#222222", col.lab = "#222222", family = "sans")

cols_st <- ifelse(plot_df$is_blr, coral, ifelse(plot_df$Category == "Karnataka", teal, navy))
bp <- barplot(plot_df$High_Exposure_Pct, names.arg = plot_df$Category, horiz = TRUE,
              las = 1, col = cols_st, border = NA,
              xlim = c(0, 34),
              xlab = "Share of Workforce in High GenAI Exposure Occupations (%)",
              main = "Geographic Concentration of GenAI Exposure: Top States & Bengaluru",
              cex.names = 0.88, cex.main = 1.08, col.main = navy)
grid(nx = NULL, ny = NA, col = lgray, lty = 1)
barplot(plot_df$High_Exposure_Pct, horiz = TRUE, add = TRUE, axes = FALSE, axisnames = FALSE,
        col = cols_st, border = NA)
abline(v = all_ind_mean, col = "#333333", lty = 2, lwd = 1.6)
text(plot_df$High_Exposure_Pct + 0.5, bp, labels = sprintf("%.1f%%", plot_df$High_Exposure_Pct),
     pos = 4, cex = 0.82, font = 2, col = "#111111", xpd = TRUE)

legend("bottomright", inset = c(0.03, 0.05), bty = "o", bg = "white", box.col = "#CCCCCC",
       legend = c("Bengaluru Urban (28.7%)", "Karnataka State (8.5%)", "Other Major States",
                  sprintf("All-India Average (%.2f%%)", all_ind_mean)),
       fill = c(coral, teal, navy, NA),
       border = c(NA, NA, NA, NA),
       lty = c(NA, NA, NA, 2), lwd = c(NA, NA, NA, 1.6),
       col = c(NA, NA, NA, "#333333"), cex = 0.82)

mtext("Source: PLFS 2023-24 weighted estimates merged with ILO (2025) GenAI scores (100% 3-digit NCO-2015 match).\nTop 12 major Indian states (>=1M workforce) shown alongside Bengaluru Urban district.",
      side = 1, line = 4.4, cex = 0.72, col = "#555555", adj = 0)
dev.off()

# ==============================================================================
# FIGURE 3: Coefficient Plot — Earnings Premium per 1 SD GenAI Exposure (95% CI)
# ==============================================================================
het <- t4[t4$Panel == "Heterogeneity", ]
het <- het[rev(seq_len(nrow(het))), ]

png("output/figures/fig3_earnings_premium_heterogeneity.png", width = 2800, height = 1750, res = 300)
par(mar = c(5.8, 11.5, 4.2, 2.8), bg = "white", col.axis = "#222222", col.lab = "#222222", family = "sans")

y_pos <- seq_len(nrow(het))
x_min <- min(0, min(het$CI95_Low)) - 0.015
x_max <- max(het$CI95_High) + 0.06

plot(het$Beta_AI, y_pos, xlim = c(x_min, x_max), ylim = c(0.5, nrow(het) + 0.5),
     yaxt = "n", pch = 19, cex = 1.35, col = navy,
     xlab = "Log Monthly Earnings Premium per +1 SD GenAI Exposure (95% CI)",
     ylab = "",
     main = "Earnings Gradient of GenAI Exposure Across Subgroups (WLS + FE)",
     cex.main = 1.12, col.main = navy)
grid(nx = NULL, ny = NA, col = lgray, lty = 1)
abline(v = 0, col = coral, lty = 2, lwd = 1.5)
segments(het$CI95_Low, y_pos, het$CI95_High, y_pos, col = navy, lwd = 2.2)
points(het$Beta_AI, y_pos, pch = 19, cex = 1.35, col = navy)
axis(2, at = y_pos, labels = het$Subgroup_or_Check, las = 1, cex.axis = 0.90, tick = FALSE)
text(het$CI95_High + 0.005, y_pos,
     labels = sprintf("+%.1f%% (SE=%.3f)", het$Implied_Pct_Premium, het$SE_AI),
     pos = 4, cex = 0.80, col = "#222222", xpd = TRUE)
mtext("Note: MoSPI-weighted WLS regressions controlling for age, age^2, education, social group, employment status, State FE,\nand 2-digit NIC Industry FE. Standard errors clustered at the district level (up to 744 districts).",
      side = 1, line = 4.4, cex = 0.72, col = "#555555", adj = 0)
dev.off()

cat("Regenerated 3 clean publication figures in output/figures/\n")
