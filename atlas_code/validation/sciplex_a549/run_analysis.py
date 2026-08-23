#!/n/groups/patel/adithya/acenv/bin/python
"""SciPlex A549 — run the shared MP drug-shift analysis (graded metric, no threshold)."""
import sys; sys.path.insert(0, "/home/adm808/cancer_atlas/validation/common")
import mp_pipeline

cfg = dict(
    name          = "sciplex_a549",
    norm_h5ad     = "/n/scratch/users/a/adm808/cancer_atlas/validation_data/sciplex3/A549/adata_A549_normalized.h5ad",
    results_dir   = "/n/scratch/users/a/adm808/cancer_atlas/results/A549/sciplex",
    drug_col      = "product_name",   # human drug name; "Vehicle" = control
    control_value = "Vehicle",
    dose_col      = "dose",           # nM
    top_dose      = 10000.0,
    min_cells     = 30,
    canary_drug   = "Dacinostat (LAQ824)",
    canary_mp     = "MP28 NRF2 targets",
)
mp_pipeline.run(cfg)
