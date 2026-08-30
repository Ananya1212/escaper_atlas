# export_mixseq_viability.R
# Reads MIX-Seq all_CL_features.rds (named list, one table per drug-vs-control comparison;
# each has DEPMAP_ID, CCLE_ID, sens = 1-AUC_avg [PRISM+GDSC], in_pool) and writes a tidy
# long CSV with ONLY the common columns, so per-drug tables (which have different
# drug-specific columns) can be combined.
#
# Output: code/results/mixseq_sensitivity.csv  -> consumed by notebook 10 (Deliverable B).
#
# EDIT the two paths to your machine (absolute paths recommended, as you found).

rds_path <- "/Users/adithyamadduri/Documents/Claude/Projects/nips/mixseq/all_CL_features.rds"
out_path <- "/Users/adithyamadduri/Documents/Claude/Projects/nips/code/results/mixseq_sensitivity.csv"

features <- readRDS(rds_path)
cat("Loaded. Comparisons:", length(features), "\n")

# Keep only the columns common to every comparison's sensitivity needs.
# (drop the 'metadata' element and any drug-specific columns; keep the universal ones)
keep_cols <- c("DEPMAP_ID", "CCLE_ID", "sens", "in_pool")

comparison_names <- setdiff(names(features), "metadata")

tidy_one <- function(nm) {
  df <- as.data.frame(features[[nm]])
  have <- intersect(keep_cols, colnames(df))
  if (!("sens" %in% have)) return(NULL)          # skip tables without a sensitivity column
  out <- df[, have, drop = FALSE]
  # standardize names
  if ("DEPMAP_ID" %in% colnames(out)) names(out)[names(out)=="DEPMAP_ID"] <- "DepMap_ID"
  if ("CCLE_ID"   %in% colnames(out)) names(out)[names(out)=="CCLE_ID"]   <- "cell_line"
  out$comparison <- nm
  out
}

parts <- lapply(comparison_names, tidy_one)
parts <- parts[!sapply(parts, is.null)]

# Align columns across parts (in case some lack DepMap_ID or in_pool), then rbind.
all_cols <- Reduce(union, lapply(parts, colnames))
parts <- lapply(parts, function(d) {
  for (c in setdiff(all_cols, colnames(d))) d[[c]] <- NA
  d[, all_cols, drop = FALSE]
})
all_long <- do.call(rbind, parts)

cat("Combined long table:", nrow(all_long), "rows x", ncol(all_long), "cols\n")
cat("Columns:\n"); print(colnames(all_long))
cat("Comparisons exported:\n"); print(sort(unique(all_long$comparison)))
cat("\nSensitivity (sens) summary:\n"); print(summary(all_long$sens))

dir.create(dirname(out_path), showWarnings = FALSE, recursive = TRUE)
write.csv(all_long, out_path, row.names = FALSE)
cat("\nWrote:", out_path, "\n")
cat("Use in notebook 10: 'comparison' (drug-expt), 'cell_line' (CCLE_ID), 'DepMap_ID', 'in_pool', 'sens'.\n")
