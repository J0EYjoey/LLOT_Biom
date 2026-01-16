import os

# ========== helpers ==========
# def _limit_blas_threads(n=1):
#     
#     os.environ.setdefault("OMP_NUM_THREADS", str(n))
#     os.environ.setdefault("MKL_NUM_THREADS", str(n))
#     os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
#     os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))
#     try:
#         from threadpoolctl import threadpool_limits
#         threadpool_limits(n)
#     except Exception:
#         pass
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import ot
from scipy.special import logsumexp
import matplotlib.pyplot as plt
from scipy.sparse import csgraph
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
 
from tqdm import tqdm
import matplotlib.pyplot as plt

from functools import partial

# RNAseq = pd.read_csv('/Data/dge_normalized.txt', sep='\t').T
# BDTNP = pd.read_csv('/Data/bdtnp.txt', sep='\t')
# LOC_PATH = '/Data/geometry.txt'
# col = BDTNP.columns.tolist()

from multiprocess import Pool
 
from llot import LLOT

RNAseq = pd.read_csv('Data/dge_normalized.txt', sep='\t').T
BDTNP = pd.read_csv('Data/bdtnp.txt', sep='\t')
LOC_PATH = 'Data/geometry.txt'
col = BDTNP.columns.tolist()
location=pd.read_csv(LOC_PATH, delimiter=" ")
RNAseq = RNAseq[col]
#BDTNP = np.log2(BDTNP + 1)
#BDTNP = BDTNP - np.mean(BDTNP, axis = 0)
#RNAseq = RNAseq - np.mean(RNAseq, axis = 0)
#col = list(BDTNP.columns)

loc = location.values
loc = loc[0:3039,:]

from multiprocess import Pool
from scipy.stats import pearsonr
from itertools import product


def _safe_pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.size != b.size or a.size == 0: return np.nan
    if a.std() == 0 or b.std() == 0:    return np.nan
    r, _ = pearsonr(a, b)
    return float(r)

# avoid pickle
_G = {}

def _init_workers(RNA_arr, SP_arr, LOC_arr, d, numitr, alpha, nn,
                  lam_ent, lam_lap, gene_names, top_n_list, renorm):
   # _limit_blas_threads(1)  #
    _G['RNA'] = RNA_arr
    _G['SP']  = SP_arr
    _G['LOC'] = LOC_arr
    _G['d'] = d; _G['numitr'] = numitr; _G['alpha'] = alpha; _G['nn'] = nn
    _G['lam_ent'] = lam_ent; _G['lam_lap'] = lam_lap
    _G['genes'] = gene_names
    _G['top_n_list'] = top_n_list
    _G['renorm'] = renorm

def _eval_one_gene(k):
    """one gene reconstruction"""
    RNA = _G['RNA']; SP = _G['SP']; LOC = _G['LOC']
    d = _G['d']; numitr = _G['numitr']; alpha = _G['alpha']; nn = _G['nn']
    lam_ent = _G['lam_ent']; lam_lap = _G['lam_lap']
    genes = _G['genes']; top_n_list = _G['top_n_list']; renorm = _G['renorm']

  
    model = LLOT(
        rna=RNA, spatial=SP, location=LOC, k=int(k),
        d=d, lambda_lap=lam_lap, lambda_ent=lam_ent,
        numitr=numitr, alpha=alpha, nn=nn
    )
    model.fit()

    y_true_sp = SP[:, k].astype(float)   #

    #  full / top-n
    def _reconstruct_k(top_n=None):
        y_ref = RNA[:, k].astype(float)  # RNA 
        pi = model.pi
        p  = pi.sum(axis=1)
        p = np.where(p > 0, p, 1.0)

        if top_n is None:
            return (pi @ y_ref) / p

        N = int(max(1, min(top_n, pi.shape[1])))
        idx = np.argpartition(pi, -N, axis=1)[:, -N:]   # (m, N)
        w_sel = np.take_along_axis(pi, idx, axis=1)     # (m, N)
        y_sel = y_ref[idx]                               # (m, N)
        num = (w_sel * y_sel).sum(axis=1)
        if renorm == 'subset':     #  if u just want subset
            den = w_sel.sum(axis=1)
        elif renorm == 'full':     #  full
            den = p
        else:
            raise ValueError("renorm must be 'subset' or 'full'")
        den = np.where(den > 0, den, 1.0)
        return num / den

    rows = []
    # full π
    rec_full = _reconstruct_k(top_n=None)
    rows.append({"gene_index": int(k), "gene_name": genes[k], "top_n": None,
                 "corr": _safe_pearson(y_true_sp, rec_full)})

    # 各 top_n
    for tn in top_n_list:
        rec_tn = _reconstruct_k(top_n=tn)
        rows.append({"gene_index": int(k), "gene_name": genes[k], "top_n": int(tn),
                     "corr": _safe_pearson(y_true_sp, rec_tn)})

    return rows

# ==========  map_async）==========
def logo_cv_grid_multiprocess_async(
    RNAseq, BDTNP, loc,
    lambda_ent_list=(12345),
    lambda_lap_list=(5, 10, 50, 200),
    d_list=(40, 60),                 # d
    numitr=10, alpha=0.5, nn=8,
    gene_subset=None,
    top_n_list=(10, 50, 100),
    renorm='subset',                 # 'subset' or 'full'
    verbose=True
):
    """
    """
    
    if isinstance(BDTNP, pd.DataFrame):
        gene_names = list(BDTNP.columns)
        SP = BDTNP.to_numpy(copy=False)
    else:
        SP = np.asarray(BDTNP)
        gene_names = [f"gene_{i}" for i in range(SP.shape[1])]
    RNA = RNAseq.to_numpy(copy=False) if isinstance(RNAseq, pd.DataFrame) else np.asarray(RNAseq)
    LOC = loc.to_numpy(copy=False) if hasattr(loc, "to_numpy") else np.asarray(loc)
    assert SP.shape[0] == LOC.shape[0], "BDTNP rows (spots) must match loc rows."

    G = SP.shape[1]
    gene_idx = list(range(G)) if gene_subset is None else list(gene_subset)

    all_rows = []
    combos = list(product(lambda_ent_list, lambda_lap_list, d_list))

    for (lam_ent, lam_lap, d) in combos:
        if verbose:
            print(f"\n[Combo] lambda_ent={lam_ent}, lambda_lap={lam_lap}, d={d} | top_n={list(top_n_list)} (renorm={renorm})")

        # parallel chunk size 
        processes = 42
        chunksize = max(1, len(gene_idx) // (processes * 2))  # 84 // 42 = 2

        p = Pool(
            processes=processes,
            initializer=_init_workers,
            initargs=(RNA, SP, LOC, d, numitr, alpha, nn,
                      lam_ent, lam_lap, gene_names, list(top_n_list), renorm)
        )
        it = p.imap_unordered(_eval_one_gene, gene_idx, chunksize=chunksize)
        async_res = p.map_async(_eval_one_gene, gene_idx, chunksize=chunksize)
        out = [rows for rows in tqdm(it, total=len(gene_idx),
                                 desc=f"Genes (lambda_ent={lam_ent}, lambda_lap={lam_lap}, d={d})")]
        p.close(); p.join()

        # 
        for rows in out:
            for r in rows:
                r.update({"lambda_ent": lam_ent, "lambda_lap": lam_lap, "d": d})
                all_rows.append(r)

        if verbose:
            tmp = pd.DataFrame([r for rows in out for r in rows])
            agg = (tmp.groupby("top_n")["corr"]
                      .agg(["mean","median","count"])
                      .sort_index())
            print(agg)

    results_df = pd.DataFrame(all_rows)
    summary_df = (results_df
                  .groupby(["lambda_ent","lambda_lap","d","top_n"])["corr"]
                  .agg(mean="mean", median="median", std="std", count="count")
                  .reset_index()
                  .sort_values(["mean","median"], ascending=False))
    return results_df, summary_df


results_df, summary_df = logo_cv_grid_multiprocess_async(
    RNAseq=RNAseq, BDTNP=BDTNP, loc=loc,
    lambda_ent_list=[0.005],
     lambda_lap_list=[1,0.5*1297], # 1 means no spatial considered 
    d_list=[-1], # run all gene 
    numitr=100, alpha=0.5, nn=8,
    gene_subset=range(84),           
    top_n_list=[1297],     
    renorm='subset',               
    verbose=True
)

#save result 
results_df.to_csv("Spatial_info_loocv__none_results.csv", index=False)
summary_df.to_csv("Spatial_info_loocv__none_summary.csv", index=False)