import os
 
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import itertools as it
import numpy as np
import pandas as pd
from multiprocessing import Pool
from llot import LLOT

# ========== read ==========
scRNA = pd.read_csv('Data/scRNA_data_new.csv', index_col=0)  # cells × genes
slide  = pd.read_csv('Data/spatial_data_new.csv', index_col=0)  # spots × genes


locations = pd.read_csv('Data/locations.csv', index_col=0)  # spots × loc
num_locations = 5000
loc = locations[:num_locations][['pxl_row_in_fullres','pxl_col_in_fullres']].values

num_cells, num_genes = scRNA.shape
print("scRNA shape:", scRNA.shape)
genes_all = scRNA.columns.to_list()    
assert genes_all == list(slide.columns), "scRNA and spatial gene not match"


#loc = locations.iloc[:num_locations][['x', 'y']].to_numpy()

# ===================
n_genes = len(genes_all)  # 322
fold_sizes = [33]*9 + [25]   
folds = []
start = 0
for size in fold_sizes:
    end = start + size
    folds.append(genes_all[start:end])
    start = end
print("fold sizes:", [len(f) for f in folds])  # [26,...,26,17]

# ========== ==========
lam_lap_list = [0.5 * num_cells]
lam_ent_list = [0.005]
d_list       = [-1]

 
alpha_fixed = 0.5    
k_fixed     = None
nn_fixed    = 8
numitr_fixed= 50

# ====================
def _run_one_fold(args):
    (fold_idx, test_genes, lam_lap, lam_ent, d) = args

    # train/test
    test_set = set(test_genes)
    train_genes = [g for g in genes_all if g not in test_set]

    
    RNA = scRNA[train_genes].copy() # cells x |train|
    SP  = slide[train_genes].copy() # spots x |train|
    LOC = loc.copy()

    # setup LLOT
    model = LLOT(
        rna=RNA, spatial=SP, location=LOC, k=k_fixed,
        d=d, lambda_lap=lam_lap, lambda_ent=lam_ent,
        numitr=numitr_fixed, alpha=alpha_fixed, nn=nn_fixed
    )
    model.fit()

    #  
    b       = scRNA[test_genes].to_numpy()     # cells x |test|
    pi      = model.pi                          # (spots x cells)
    rec_mat = pi.dot(b)                         # spots x |test|
    ref_mat = slide[test_genes].to_numpy()      # spots x|test|

    out = []
    for j, g in enumerate(test_genes):
        rec = rec_mat[:, j]
        ref = ref_mat[:, j]
        if np.std(rec) == 0 or np.std(ref) == 0:
            r = 0.0   # or np.nan
        else:
            r = float(np.corrcoef(rec, ref)[0, 1])
        out.append({
            "fold": fold_idx,
            "gene": g,
            "correlation": r,
            "lam_lap": lam_lap,
            "lam_ent": lam_ent,
            "d": d
        })
    return out

# ==================
if __name__ == "__main__":
    all_results = []

   
    for lam_lap, lam_ent, d in it.product(lam_lap_list, lam_ent_list, d_list):
        print(f"\n=== Combo: lam_lap={lam_lap:.3f}, lam_ent={lam_ent}, d={d} ===")

       
        tasks = [(fold_idx+1, folds[fold_idx], lam_lap, lam_ent, d) for fold_idx in range(10)]

        with Pool(processes=10) as pool:
            # imap_unordered list(list[dict])
            for fold_out in pool.imap_unordered(_run_one_fold, tasks):
                all_results.extend(fold_out)
                #  
                this_fold = fold_out[0]["fold"]
                fold_mean = np.mean([x["correlation"] for x in fold_out])
                print(f"[Combo d={d}, lam_lap={lam_lap:.3f}, lam_ent={lam_ent}] "
                      f"Fold {this_fold} mean corr = {fold_mean:.4f}")

        #  
        combo_df = pd.DataFrame([r for r in all_results
                                 if r["lam_lap"]==lam_lap and r["lam_ent"]==lam_ent and r["d"]==d])
        combo_tag = f"d{d}_lap{int(lam_lap)}_ent{str(lam_ent).replace('.','p')}"
        combo_df.sort_values(["fold","gene"]).to_csv(f"100itr_LLOT2_10fold_results__{combo_tag}.csv", index=False)
        print(f"Saved per-combo results -> LLOT2_10fold_results__{combo_tag}.csv")

 
    results_df = pd.DataFrame(all_results).sort_values(["lam_lap","lam_ent","d","fold","gene"]).reset_index(drop=True)
    results_df.to_csv("100itr_LLOT2_10fold_results__ALL.csv", index=False)
    print("\nSaved ALL results -> 100itr_LLOT2_10fold_results__ALL.csv")

   
    summary = (
        results_df
        .groupby(["lam_lap","lam_ent","d","fold"])["correlation"]
        .agg(["mean","median","count"])
        .reset_index()
    )
    # overall results
    overall = (
        results_df
        .groupby(["lam_lap","lam_ent","d"])["correlation"]
        .agg(mean="mean", median="median", count="count")
        .reset_index()
    )
    summary.to_csv("100itr_LLOT2_10fold_summary_per_fold.csv", index=False)
    overall.to_csv("100itr_LLOT2_10fold_summary_overall.csv", index=False)
    print("Saved summaries -> 100itr_LLOT2_10fold_summary_per_fold.csv, 100itr_LLOT2_10fold_summary_overall.csv")


