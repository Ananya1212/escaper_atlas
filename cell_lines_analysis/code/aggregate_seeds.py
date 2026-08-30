#!/usr/bin/env python
"""
aggregate_seeds.py — combine per-seed metrics into mean +/- SEM.

Run AFTER the seed sweep (run_sciplex.py / run_mixseq.py for --seed 0..4) and after the
manuscript draft is frozen. Reads results/seed_<N>/{sciplex,mixseq}_metrics.csv and writes
results/aggregated_metrics.csv with, per metric: mean, sd, sem, n_seeds, and the per-seed
values. Per collaborator guidance, attach SE in the paper ONLY to quantities that actually
vary; deterministic metrics (atlas means, nutlin rho, drug rankings) will show sem~0 and are
reported as single values.

    python aggregate_seeds.py --seeds 0 1 2 3 4
"""
import argparse, os, glob
import numpy as np, pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0,1,2,3,4])
    ap.add_argument('--resdir', default='results')
    args=ap.parse_args()

    rows=[]
    for kind in ['sciplex','mixseq']:
        # collect each seed's single-row metrics file
        per_seed={}
        for s in args.seeds:
            f=os.path.join(args.resdir,f'seed_{s}',f'{kind}_metrics.csv')
            if os.path.exists(f):
                per_seed[s]=pd.read_csv(f).iloc[0]
        if not per_seed:
            print(f'[{kind}] no metric files found for seeds {args.seeds}'); continue
        df=pd.DataFrame(per_seed).T   # index=seed, cols=metrics
        for metric in df.columns:
            vals=pd.to_numeric(df[metric], errors='coerce').dropna().values
            if len(vals)==0: continue
            mean=vals.mean(); sd=vals.std(ddof=1) if len(vals)>1 else 0.0
            sem=sd/np.sqrt(len(vals)) if len(vals)>1 else 0.0
            rows.append(dict(dataset=kind, metric=metric, mean=round(mean,4), sd=round(sd,4),
                             sem=round(sem,4), n_seeds=len(vals),
                             per_seed=';'.join(f'{v:.4f}' for v in vals)))
    out=pd.DataFrame(rows)
    out_path=os.path.join(args.resdir,'aggregated_metrics.csv')
    out.to_csv(out_path, index=False)
    print(f'Wrote {out_path} ({len(out)} metrics)')
    print('\n=== mean +/- SEM across seeds (report SE only where sem is non-trivial) ===')
    for _,r in out.iterrows():
        flag=' <- varies' if r['sem']>1e-4 else ''
        print(f"  [{r['dataset']:7s}] {r['metric']:32s} {r['mean']:.4f} +/- {r['sem']:.4f} (n={r['n_seeds']}){flag}")

if __name__=='__main__': main()
