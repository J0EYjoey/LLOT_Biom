import os
# ==========
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import itertools as it
import numpy as np
import pandas as pd
from multiprocessing import Pool
from llot import LLOT

# ====================
scRNA = pd.read_csv('Data/scRNA_cv.csv', index_col=0)   # cells × genes
slide  = pd.read_csv('Data/slideseq_cv.csv', index_col=0)  # spots × genes
locations = pd.read_csv('Data/Slide_seq_loc.csv', index_col=0)

num_cells, num_genes = scRNA.shape
print("scRNA shape:", scRNA.shape)
genes_all = scRNA.columns.to_list()   #  
assert genes_all == list(slide.columns), "scRNA and spatial data don't match"

#  
num_locations = 11626
loc = locations.iloc[:num_locations][['x', 'y']].to_numpy()

# ====================
n_genes = len(genes_all)  # 251
fold_sizes = [26]*9 + [n_genes - 26*9]  # [26,...,26,17]
folds = []
start = 0
for size in fold_sizes:
    end = start + size
    folds.append(genes_all[start:end])
    start = end
print("fold sizes:", [len(f) for f in folds])  # [26,...,26,17]

# ====================
lam_lap_list = [1,0.5 * num_cells] # 1 means no spatial considered 
lam_ent_list = [0.05] # 0.005 will encounter numerical unstability and convergence issue.
d_list       = [-1] #no pca

# 
alpha_fixed = 0.5    
k_fixed     = None
nn_fixed    = 8
numitr_fixed= 50

# ========== ）==========
def _run_one_fold(args):
    
    (fold_idx, test_genes, lam_lap, lam_ent, d) = args

 
    test_set = set(test_genes)
    train_genes = [g for g in genes_all if g not in test_set]

 
    RNA = scRNA[train_genes].copy() # cells × |train|
    SP  = slide[train_genes].copy() # spots × |train|
    LOC = loc.copy()

    # setup LLOT
    model = LLOT(
        rna=RNA, spatial=SP, location=LOC, k=k_fixed,
        d=d, lambda_lap=lam_lap, lambda_ent=lam_ent,
        numitr=numitr_fixed, alpha=alpha_fixed, nn=nn_fixed
    )
    model.fit()

 
    b       = scRNA[test_genes].to_numpy()     # cells × |test|
    pi      = model.pi                          # (spots × cells)
    rec_mat = pi.dot(b)                         # spots × |test|
    ref_mat = slide[test_genes].to_numpy()      # spots × |test|

    out = []
    for j, g in enumerate(test_genes):
        rec = rec_mat[:, j]
        ref = ref_mat[:, j]
        if np.std(rec) == 0 or np.std(ref) == 0:
            r = 0.0   #  or np.nan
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

# ====================
if __name__ == "__main__":
    all_results = []

    #
    for lam_lap, lam_ent, d in it.product(lam_lap_list, lam_ent_list, d_list):
        print(f"\n=== Combo: lam_lap={lam_lap:.3f}, lam_ent={lam_ent}, d={d} ===")

        # 
        tasks = [(fold_idx+1, folds[fold_idx], lam_lap, lam_ent, d) for fold_idx in range(10)]

        #  
        with Pool(processes=5) as pool:
            
            for fold_out in pool.imap_unordered(_run_one_fold, tasks):
                all_results.extend(fold_out)
               
                this_fold = fold_out[0]["fold"]
                fold_mean = np.mean([x["correlation"] for x in fold_out])
                print(f"[Combo d={d}, lam_lap={lam_lap:.3f}, lam_ent={lam_ent}] "
                      f"Fold {this_fold} mean corr = {fold_mean:.4f}")

         
        combo_df = pd.DataFrame([r for r in all_results
                                 if r["lam_lap"]==lam_lap and r["lam_ent"]==lam_ent and r["d"]==d])
        combo_tag = f"d{d}_lap{int(lam_lap)}_ent{str(lam_ent).replace('.','p')}"
        combo_df.sort_values(["fold","gene"]).to_csv(f"SPA_PCA_LLOT_Res/PCA_LLOT_10fold_results__{combo_tag}.csv", index=False)
        print(f"Saved per-combo results -> PCA_LLOT_10fold_results__{combo_tag}.csv")

    
    results_df = pd.DataFrame(all_results).sort_values(["lam_lap","lam_ent","d","fold","gene"]).reset_index(drop=True)
    results_df.to_csv("SPA_PCA_LLOT_Res/PCA_LLOT_10fold_results__ALL.csv", index=False)
    print("\nSaved ALL results -> PCA_LLOT_10fold_results__ALL.csv")

  
    summary = (
        results_df
        .groupby(["lam_lap","lam_ent","d","fold"])["correlation"]
        .agg(["mean","median","count"])
        .reset_index()
    )
    
    overall = (
        results_df
        .groupby(["lam_lap","lam_ent","d"])["correlation"]
        .agg(mean="mean", median="median", count="count")
        .reset_index()
    )
    # save to PCA_LLOT_Res/
    summary.to_csv("SPA_PCA_LLOT_Res/PCA_LLOT_10fold_summary_per_fold.csv", index=False)
    overall.to_csv("SPA_PCA_LLOT_Res/PCA_LLOT_10fold_summary_overall.csv", index=False)
    print("Saved summaries -> PCA_LLOT_10" \
    "fold_summary_per_fold.csv, PCA_LLOT_10fold_summary_overall.csv")


