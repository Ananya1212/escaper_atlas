#!/usr/bin/env python
"""
run_patient_icb.py — patient immunotherapy (ICB) escape extension, seeded.

    python run_patient_icb.py --seed 0    ... (0..4)

Tests whether the escaper-fraction statistic — defined exactly as in sci-Plex/MIX-Seq
(depth/library-normalized -> log1p -> scale -> PCA(25) -> Mahalanobis within a baseline
distribution, escape = distance <= 90th percentile of the baseline's own distances) —
extends to PRIMARY PATIENT tumors profiled before/after checkpoint blockade, and whether
the per-patient escaper fraction differs between Responders and Non-responders.

Two public cohorts (download into primary_data/immunotherapy/ first):
  - GSE120575  Sade-Feldman 2018 melanoma, CD45+ Smart-seq2, 16,291 cells.
               Response + Pre/Post labels are IN the GEO patient table.
  - GSE123813  Yost 2019 BCC, 10x, with the authors' published cluster labels in metadata.
               Response labels are NOT in GEO -> filled from the paper (see YOST_RESPONSE).

CELL TYPING (the key rigor point): we do NOT use ad-hoc marker thresholds. Cell types are
assigned with CellTypist (pretrained 'Immune_All_Low' immune reference) so the CD8 T-cell
definition comes from an external published atlas, not from us. For Yost we additionally
cross-check CellTypist against the authors' own cluster labels (free validation).

The escape statistic is then run TWO ways, per collaborator guidance (composition is the
obvious confound in mixed CD45+ data):
  (A) ALL CD45+ cells  -- the pooled number (can reflect cell-type composition)
  (B) CD8 T cells only -- the composition-controlled number (the one that must hold)

Outputs (results/seed_<SEED>/):
  patient_icb_celltypist.csv         per-cell CellTypist labels (+ Yost author label)
  patient_icb_escape_allcells.csv    per-patient escaper fraction, all CD45+ cells
  patient_icb_escape_cd8.csv         per-patient escaper fraction, CD8 T cells only
  patient_icb_metrics.csv            headline scalars (R vs NR means + Mann-Whitney p),
                                     for aggregate_seeds.py to combine across seeds.

NOTE: requires the CellTypist model, which downloads from the internet on first use
(blocked in some sandboxes; runs fine on a normal machine). Run once to cache it.
"""
import argparse, os, gzip, csv, gc
import numpy as np, pandas as pd, anndata as ad, scanpy as sc
from sklearn.decomposition import PCA
from scipy.stats import mannwhitneyu

# ----------------------------- config (identical to sci-Plex/MIX-Seq) -----------------------------
PCS = 25
ESC_PCTILE = 90
MIN_CELLS = 20          # per-patient minimum cells (pre AND post) to include a patient
HVG = 2000
ICB_DIR = os.environ.get('ICB_DIR', '../primary_data/immunotherapy')
G575 = os.path.join(ICB_DIR, 'GSE120575')
G813 = os.path.join(ICB_DIR, 'GSE123813')

# Yost 2019 BCC per-patient anti-PD-1 response (RECIST), from Yost et al. Nat Med 2019,
# Supplementary Table 1. *** VERIFY/COMPLETE these against the paper before trusting the
# BCC result *** — left explicit and editable rather than guessed. 'R'/'NR'/None(=unknown).
YOST_RESPONSE = {
    'su001': None, 'su002': None, 'su003': None, 'su004': None, 'su005': None,
    'su006': None, 'su007': None, 'su008': None, 'su009': None, 'su010': None, 'su012': None,
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--outdir', default='results')
    p.add_argument('--model', default='Immune_All_Low.pkl',
                   help="CellTypist model name (downloads on first use)")
    return p.parse_args()


# ----------------------------- shared escape statistic -----------------------------
def _sanitize(a):
    import scipy.sparse as sp
    if sp.issparse(a.X):
        a.X = a.X.toarray()
    a.X = np.nan_to_num(np.asarray(a.X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return a


def to_lognorm(a):
    """Bring .X to ln(CP10K+1) given a.uns['xform'].
       'counts'  : raw counts                      -> normalize_total(1e4) -> log1p
       'log2tpm' : log2(TPM+1) [GSE120575 melanoma] -> undo to TPM -> normalize_total -> log1p
    NOTE: GSE120575 ships log2(TPM+1) (ACTB ~11-12, max ~16), so it must NOT be treated as
    linear TPM and re-normalized blindly -- that double-normalizes the melanoma data.
    """
    x = a.uns.get('xform', 'counts')
    if x == 'log2tpm':
        a.X = np.maximum(np.power(2.0, np.asarray(a.X, dtype=np.float32)) - 1.0, 0.0)
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a


def embed(adata, SEED):
    """-> ln(CP10K+1) (transform-aware) -> HVG -> scale -> PCA(25). Returns Z."""
    a = to_lognorm(_sanitize(adata.copy()))
    sc.pp.highly_variable_genes(a, n_top_genes=min(HVG, a.n_vars - 1))
    aH = a[:, a.var.highly_variable].copy()
    X = sc.pp.scale(aH, max_value=10, copy=True).X
    X = np.asarray(X)
    Z = PCA(PCS, random_state=SEED).fit_transform(np.nan_to_num(X))
    return Z.astype(np.float32)


def esc_frac(Z, base_idx, test_idx):
    """fraction of test cells within the baseline distribution (Mahalanobis <= 90th pct of baseline)."""
    mu = Z[base_idx].mean(0)
    ci = np.linalg.pinv(np.cov(Z[base_idx].T) + 1e-3 * np.eye(Z.shape[1]))
    th = np.percentile(np.sqrt(np.einsum('ij,jk,ik->i', Z[base_idx] - mu, ci, Z[base_idx] - mu)), ESC_PCTILE)
    md = np.sqrt(np.einsum('ij,jk,ik->i', Z[test_idx] - mu, ci, Z[test_idx] - mu))
    return float((md <= th).mean())


def per_patient_escape(Z, tp, resp, pat, label):
    """paired pre/post escaper fraction per patient (baseline = that patient's Pre cells)."""
    rows = []
    for p in np.unique(pat):
        pi = np.where(pat == p)[0]
        pre = pi[tp[pi] == 'Pre']; post = pi[tp[pi] == 'Post']
        r = resp[pi][0]
        if len(pre) >= MIN_CELLS and len(post) >= MIN_CELLS and r in ('Responder', 'Non-responder'):
            rows.append(dict(dataset=label, patient=p, response=r,
                             n_pre=len(pre), n_post=len(post),
                             escaper_frac=esc_frac(Z, pre, post)))
    return pd.DataFrame(rows)


def rvnr_stats(df):
    """R vs NR mean escaper fraction + Mann-Whitney p (returns dict)."""
    R = df[df.response == 'Responder'].escaper_frac
    NR = df[df.response == 'Non-responder'].escaper_frac
    out = dict(n_R=len(R), n_NR=len(NR),
               esc_R=round(R.mean(), 4) if len(R) else np.nan,
               esc_NR=round(NR.mean(), 4) if len(NR) else np.nan)
    out['mw_p'] = round(float(mannwhitneyu(R, NR)[1]), 4) if (len(R) >= 3 and len(NR) >= 3) else np.nan
    return out


# ----------------------------- data loaders -----------------------------
def load_gse120575():
    """Sade-Feldman melanoma: TPM matrix + patient table (response & Pre/Post are in GEO)."""
    f = gzip.open(os.path.join(G575, 'GSE120575_patient_ID_single_cells.txt.gz'), 'rt', errors='replace')
    rows = list(csv.reader(f, delimiter='\t'))
    h = [i for i, r in enumerate(rows) if r and r[0].strip() == 'Sample name'][0]
    meta = {}
    for r in rows[h + 1:]:
        if not r or not r[0].startswith('Sample'):
            continue
        cell = r[1].strip(); pid = r[4].strip(); resp = r[5].strip()
        tp = 'Pre' if pid.startswith('Pre') else 'Post'
        meta[cell] = (tp, resp, pid.replace('Pre_', '').replace('Post_', ''))
    # TPM matrix: genes x cells, with a trailing-tab empty column and a Pre/Post row (skiprows=[1]).
    M = pd.read_csv(os.path.join(G575, 'GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz'),
                    sep='\t', index_col=0, skiprows=[1])
    M = M.loc[:, [c for c in M.columns if c in meta]]          # drops trailing empty col + unknowns
    a = ad.AnnData(M.T.values.astype(np.float32),
                   obs=pd.DataFrame(index=list(M.columns)),
                   var=pd.DataFrame(index=list(M.index)))
    a.obs['timepoint'] = [meta[c][0] for c in a.obs_names]
    a.obs['response']  = [meta[c][1] for c in a.obs_names]
    a.obs['patient']   = [meta[c][2] for c in a.obs_names]
    a.obs['author_label'] = 'NA'           # Sade-Feldman ships no per-cell label
    a.uns['xform'] = 'log2tpm'             # GSE120575 is log2(TPM+1), NOT linear TPM
    return a


def load_gse123813_bcc():
    """Yost BCC: raw counts + authors' metadata (cluster labels present; response from YOST_RESPONSE)."""
    md = pd.read_csv(os.path.join(G813, 'GSE123813_bcc_all_metadata.txt.gz'), sep='\t')
    md = md.set_index('cell.id')
    C = pd.read_csv(os.path.join(G813, 'GSE123813_bcc_scRNA_counts.txt.gz'), sep='\t', index_col=0)
    cells = [c for c in C.columns if c in md.index]
    C = C[cells]
    a = ad.AnnData(C.T.values.astype(np.float32),
                   obs=pd.DataFrame(index=cells),
                   var=pd.DataFrame(index=list(C.index)))
    a.obs['timepoint']    = ['Pre' if md.loc[c, 'treatment'] == 'pre' else 'Post' for c in cells]
    a.obs['patient']      = [md.loc[c, 'patient'] for c in cells]
    a.obs['author_label'] = [md.loc[c, 'cluster'] for c in cells]
    a.obs['response']     = [{'R': 'Responder', 'NR': 'Non-responder'}.get(
                                YOST_RESPONSE.get(md.loc[c, 'patient']), 'unknown') for c in cells]
    a.uns['xform'] = 'counts'
    return a


# ----------------------------- CellTypist annotation -----------------------------
def annotate_celltypist(a, model_name):
    """Assign cell types with the CellTypist pretrained immune reference (external, not ad-hoc)."""
    import celltypist
    from celltypist import models
    try:
        models.download_models(model=[model_name])
    except Exception as e:
        print(f"  [celltypist] model download skipped/failed ({e}); assuming cached.")
    # CellTypist expects log1p CPM/1e4 in .X
    b = to_lognorm(_sanitize(a.copy()))
    b.X = np.nan_to_num(np.asarray(b.X, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pred = celltypist.annotate(b, model=model_name, majority_voting=True)
    lab = pred.predicted_labels
    col = 'majority_voting' if 'majority_voting' in lab.columns else 'predicted_labels'
    return lab[col].astype(str).values


def is_cd8(labels):
    """boolean mask for CD8 T cells from CellTypist Immune_All_Low labels.

    The Immune_All_Low atlas names CD8 cells as 'cytotoxic T cells' variants
    (e.g. 'Tem/Temra cytotoxic T cells', 'Tcm/Naive cytotoxic T cells',
    'Trm cytotoxic T cells', 'MAIT cells'), most of which do NOT contain the
    literal 'cd8'. We therefore match the atlas's cytotoxic-CD8 vocabulary.
    Authors' Yost labels (e.g. 'CD8_mem_T_cells') still match via 'cd8'.
    """
    L = pd.Series(labels).str.lower()
    return (L.str.contains('cytotoxic') |          # CellTypist CD8 naming
            L.str.contains('cd8')).fillna(False).values  # Yost author labels + any explicit CD8


# ----------------------------- main -----------------------------
def main():
    args = get_args(); SEED = args.seed; np.random.seed(SEED)
    OUT = os.path.join(args.outdir, f'seed_{SEED}'); os.makedirs(OUT, exist_ok=True)
    def save(df, name):
        df.to_csv(os.path.join(OUT, name), index=False); print(f'  saved {name} ({len(df)})')

    metrics = {}
    all_labels = []
    all_cells = {'allcells': [], 'cd8': []}

    cohorts = []
    if os.path.isdir(G575):
        cohorts.append(('GSE120575_melanoma', load_gse120575))
    if os.path.isdir(G813):
        cohorts.append(('GSE123813_bcc', load_gse123813_bcc))

    for name, loader in cohorts:
        print(f'=== {name} ===')
        a = loader()
        print(f'  cells {a.n_obs}, Pre {(a.obs.timepoint=="Pre").sum()}, Post {(a.obs.timepoint=="Post").sum()}')

        # 1) CellTypist annotation (external reference, seeded embedding downstream)
        ct = annotate_celltypist(a, args.model)
        a.obs['celltypist'] = ct
        lab_df = a.obs[['timepoint', 'patient', 'response', 'author_label']].copy()
        lab_df['celltypist'] = ct; lab_df['dataset'] = name; lab_df['cell'] = a.obs_names
        all_labels.append(lab_df)

        # Yost cross-check: CellTypist CD8 vs authors' CD8 cluster agreement
        if (a.obs['author_label'] != 'NA').any():
            auth_cd8 = a.obs['author_label'].str.contains('CD8', case=False, na=False).values
            ct_cd8 = is_cd8(ct)
            agree = float((auth_cd8 == ct_cd8).mean())
            metrics[f'{name}_celltypist_vs_author_cd8_agree'] = round(agree, 3)
            print(f'  CellTypist-vs-author CD8 agreement: {agree:.3f}')

        # 2) escape statistic, ALL CD45+ cells
        Z = embed(a, SEED)
        ppA = per_patient_escape(Z, a.obs.timepoint.values, a.obs.response.values, a.obs.patient.values, name)
        all_cells['allcells'].append(ppA)

        # 3) escape statistic, CD8 T cells ONLY (composition-controlled)
        m = is_cd8(ct)
        print(f'  CD8 T cells (CellTypist): {int(m.sum())} of {a.n_obs} ({100*m.mean():.1f}%)')
        if m.sum() > 50:
            a8 = a[m].copy()
            Z8 = embed(a8, SEED)
            ppC = per_patient_escape(Z8, a8.obs.timepoint.values, a8.obs.response.values,
                                     a8.obs.patient.values, name)
            all_cells['cd8'].append(ppC)
        del a, Z; gc.collect()

    # write per-cell labels + per-patient tables
    if all_labels:
        save(pd.concat(all_labels, ignore_index=True), 'patient_icb_celltypist.csv')
    dfA = pd.concat(all_cells['allcells'], ignore_index=True) if all_cells['allcells'] else pd.DataFrame()
    dfC = pd.concat(all_cells['cd8'], ignore_index=True) if all_cells['cd8'] else pd.DataFrame()
    save(dfA, 'patient_icb_escape_allcells.csv')
    save(dfC, 'patient_icb_escape_cd8.csv')

    # headline metrics: R vs NR, per cohort, all-cells and CD8
    for label, df in [('allcells', dfA), ('cd8', dfC)]:
        for name in df.dataset.unique() if len(df) else []:
            sub = df[df.dataset == name]
            s = rvnr_stats(sub)
            for k, v in s.items():
                metrics[f'{name}_{label}_{k}'] = v
    pd.DataFrame([metrics]).to_csv(os.path.join(OUT, 'patient_icb_metrics.csv'), index=False)
    print(f'=== DONE seed {SEED} -> {OUT}/patient_icb_metrics.csv ===')
    print(pd.Series(metrics).to_string())


if __name__ == '__main__':
    main()
