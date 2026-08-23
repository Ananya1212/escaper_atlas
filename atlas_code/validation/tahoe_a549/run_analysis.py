#!/n/groups/patel/adithya/acenv/bin/python
"""Tahoe A549 — run the SHARED MP drug-shift analysis (identical to SciPlex)."""
import sys; sys.path.insert(0, "/home/adm808/cancer_atlas/validation/common")
import mp_pipeline

cfg = dict(
    name          = "tahoe_a549",
    norm_h5ad     = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/tahoe/A549/adata_A549_normalized.h5ad",
    results_dir   = "/n/scratch/users/a/adm808/cancer_atlas/results/A549/tahoe",
    drug_col      = "drug",          # Tahoe drug name; "DMSO_TF" = vehicle control
    control_value = "DMSO_TF",
    dose_col      = "conc",          # uM (0.05 / 0.5 / 5.0)
    top_dose      = 5.0,
    min_cells     = 30,
    canary_drug   = None,            # set after checking Tahoe's HDAC-inhibitor panel
    canary_mp     = "MP28 NRF2 targets",
)
mp_pipeline.run(cfg)
