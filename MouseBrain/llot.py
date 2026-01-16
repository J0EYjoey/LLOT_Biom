import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import ot
from scipy.special import logsumexp
import matplotlib.pyplot as plt
from scipy.sparse import csgraph
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsTransformer

class LLOT:
    def __init__(self, rna, spatial, location, k,
                 d=40,  lambda_ent=0.06, lambda_lap=0.06,
                 numitr=10, alpha=0.5, nn=8):
        """
        Parameters
        ----------
        rna : pd.DataFrame or ndarray
            RNA-seq reference data (cells x genes).
        spatial : pd.DataFrame or ndarray
            Spatial expression data (spots x genes).
        location : pd.DataFrame or ndarray
            Spatial coordinates (spots x 2 or 3).
        k : int
            Index of gene to hold out (leave-one-gene-out).
        """
        # RNA
        if isinstance(rna, pd.DataFrame):
            self.RNAseq = rna.copy()   # genes x cells
            colnames = list(rna.columns)
        elif isinstance(rna, np.ndarray):
            self.RNAseq = pd.DataFrame(rna)
            colnames = list(range(rna.shape[1]))
        else:
            raise TypeError("rna must be a pandas.DataFrame or numpy.ndarray")

        # Spatial
        if isinstance(spatial, pd.DataFrame):
            self.spatial = spatial.copy()
            self.col = list(spatial.columns)
        elif isinstance(spatial, np.ndarray):
            self.spatial = pd.DataFrame(spatial, columns=colnames)
            self.col = colnames
        else:
            raise TypeError("spatial must be a pandas.DataFrame or numpy.ndarray")

        # Location
        if isinstance(location, pd.DataFrame):
            self.location = location.copy()
        elif isinstance(location, np.ndarray):
            self.location = pd.DataFrame(location)
        else:
            raise TypeError("location must be a pandas.DataFrame or numpy.ndarray")

        self.k = k
        self.d = d
        self.nn = nn
        self.lambda_lap = lambda_lap
        self.lambda_ent = lambda_ent
        self.numitr = numitr
        self.alpha = alpha

        self._prepare_data()
    
    def _prepare_data(self):
        loc = self.location.values

        transform = KNeighborsTransformer(n_neighbors=self.nn, mode='connectivity')
        loc_con_knn = transform.fit_transform(loc)
         
        aff = (loc_con_knn + loc_con_knn.T) / 2
        self.L = csgraph.laplacian(aff)
        
        self.col = self.spatial.columns.tolist()
        self.feature = self.col.copy()
        # self.feature.remove(self.col[self.k])
        self.X = self.RNAseq[self.feature].values
        self.Z = self.spatial[self.feature].values
        # Apply PCA if dimension specified
        if self.d > 0: # -1 means no PCA
            pca = PCA(n_components=self.d)
            pca.fit(self.Z)
            self.X = pca.transform(self.X)
            self.Z = pca.transform(self.Z)
        
        
        self.m, self.n = self.spatial.shape[0], self.RNAseq.shape[0]
        self.p = np.ones(self.m) / float(self.m)
        self.q = np.ones(self.n) / float(self.n)
        std_X = np.std(self.X, axis=0).astype(float)
        std_Z = np.std(self.Z, axis=0).astype(float)
       
        #Ahat =np.std(sel.fZ,axis=0)/np.std(self.X,axis=0)
        #bhat = np.mean(self.Z,axis =0 )- Ahat* np.mean(self.X,0)
        #self. A =1/Ahat
        #self.b = -bhat/Ahat

        #X_hat = (self.Z-bhat)/Ahat

        self.A = std_Z / (std_X + 1e-12)
        #bhat = np.mean(T0,axis =0 )- Ahat* np.mean(X_pre,0)


        self.B =  np.mean(self.Z, axis=0) - self.A * np.mean(self.X, axis=0)
        self.u = np.zeros(self.m)
        self.v = np.zeros(self.n)
        self.pi = np.ones((self.m, self.n))/(self.m * self.n)
    
    def LM(self, X, a, b):
        """
        Vectorized linear mapping.
        Each column of X is scaled and shifted:
            Y[:,k] = a[k] * X[:,k] + b[k]
        Parameters
        ----------
        X : ndarray of shape (n, d)
            Input features.
        a : float or ndarray of shape (d,)
            Scale factors per dimension (or scalar).
        b : float or ndarray of shape (d,)
            Shifts per dimension (or scalar).
        Returns
        -------
        Y : ndarray of shape (n, d)
            Transformed features.
        """
        return X * a + b


    def train(self, Z, X, W, approx=False, sample_pairs=200_000, rng=None, eps=1e-12):
        """
        Weighted simple linear regression of X on Z using pair weights W.
        For each dimension k:
            X^{(k)}  =  alpha_k * Z^{(k)} + beta_k
        where expectations are defined under distribution proportional to W_ij.

        Parameters
        ----------
        Z : ndarray of shape (m, d)
            Source samples.
        X : ndarray of shape (n, d)
            Target samples.
        W : ndarray or sparse matrix of shape (m, n)
            Pairwise weight matrix (not necessarily normalized).
        approx : bool, default=False
            If True, use Monte Carlo approximation by sampling pairs (i,j) ~ W/sum(W).
        sample_pairs : int, default=200000
            Number of pairs to sample in Monte Carlo mode.
        rng : np.random.Generator, optional
            Random generator for Monte Carlo sampling.
        eps : float, default=1e-12
            Numerical safeguard for zero variance.

        Returns
        -------
        alpha : ndarray of shape (d,)
            Estimated slopes for each dimension.
        beta : ndarray of shape (d,)
            Estimated intercepts for each dimension.
        """
        import numpy as np
        from scipy.sparse import issparse

        Z = np.asarray(Z, dtype=float)
        X = np.asarray(X, dtype=float)
        if Z.ndim == 1: Z = Z[:, None]
        if X.ndim == 1: X = X[:, None]
        m, d = Z.shape
        n = X.shape[0]
        assert X.shape[1] == d, "Z and X must have the same feature dimension"

        W_sum = float(W.sum())
        if W_sum <= 0:
            # Degenerate case: fall back to unweighted means
            Ex = Z.mean(axis=0)
            Ey = X.mean(axis=0)
            Ex2 = (Z**2).mean(axis=0)
            varx = np.maximum(Ex2 - Ex**2, 0.0)
            alpha = np.where(varx > eps, 0.0, 0.0)
            beta = Ey - alpha * Ex
            return alpha.astype(float), beta.astype(float)

        if not approx:
            # Exact computation of weighted moments
            if issparse(W):
                p = W @ np.ones(n, dtype=float)   # row marginals
                q = W.T @ np.ones(m, dtype=float) # col marginals
                WX = W @ X
            else:
                p = W @ np.ones(n, dtype=float)
                q = W.T @ np.ones(m, dtype=float)
                WX = W @ X

            p /= W_sum
            q /= W_sum

            Ex  = (p[:, None] * Z).sum(axis=0)
            Ey  = (q[:, None] * X).sum(axis=0)
            Ex2 = (p[:, None] * (Z * Z)).sum(axis=0)
            Exy = (Z * WX).sum(axis=0) / W_sum

            varx  = np.maximum(Ex2 - Ex * Ex, 0.0)
            covxy = Exy - Ex * Ey

            alpha = np.where(varx > eps, covxy / varx, 0.0)
            beta  = Ey - alpha * Ex
            return alpha.astype(float), beta.astype(float)

        else:
            # Monte Carlo approximation of weighted moments
            if rng is None:
                rng = np.random.default_rng()

            s = int(min(sample_pairs, m * n))
            if issparse(W):
                W_coo = W.tocoo()
                rows, cols, vals = W_coo.row, W_coo.col, W_coo.data
                probs = vals / vals.sum()
                idx = rng.choice(len(vals), size=s, replace=True, p=probs)
                ii = rows[idx]
                jj = cols[idx]
                w = np.ones(s, dtype=float) / s
            else:
                row_sums = W @ np.ones(n, dtype=float)
                if row_sums.sum() <= 0:
                    ii = rng.integers(0, m, size=s)
                    jj = rng.integers(0, n, size=s)
                    w  = np.ones(s, dtype=float) / s
                else:
                    p_row = row_sums / row_sums.sum()
                    ii = rng.choice(m, size=s, replace=True, p=p_row)

                    jj = np.empty(s, dtype=int)
                    for t in range(s):
                        i = ii[t]
                        row = W[i, :]
                        rs = row_sums[i]
                        if rs <= 0:
                            jj[t] = rng.integers(0, n)
                        else:
                            pj = row / rs
                            jj[t] = rng.choice(n, p=pj)

                    w = np.ones(s, dtype=float) / s

            z = Z[ii, :]
            x = X[jj, :]

            Ex  = (w[:, None] * z).sum(axis=0)
            Ey  = (w[:, None] * x).sum(axis=0)
            Ex2 = (w[:, None] * (z * z)).sum(axis=0)
            Exy = (w[:, None] * (z * x)).sum(axis=0)

            varx  = np.maximum(Ex2 - Ex * Ex, 0.0)
            covxy = Exy - Ex * Ey

            alpha = np.where(varx > eps, covxy / varx, 0.0)
            beta  = Ey - alpha * Ex
            return alpha.astype(float), beta.astype(float)
    
    def fit(self):
        

        # ---- Warm start----
        scale = 1
        if self.lambda_ent < 0.005:
            N_warm  = 1000
        else:
            N_warm  = 50
        #Y = self.LM(self.Z, self.A, self.B)               #  [n, d]
       # M = ot.dist(Y, self.X)  # Z:spatial, X: RNA 
        for _ in range(N_warm):
            Y = self.LM(self.X, self.A, self.B)               #  [n, d]
            M = ot.dist(self.Z, Y)  
            
            scale = M.mean() + 1e-12
            M = M / scale # [n, m] dense
            Mr = -M / self.lambda_ent
            self.v = np.log(self.q) - logsumexp(Mr + self.u[:, None], axis=0)
            self.u = np.log(self.p) - logsumexp(Mr + self.v[None, :], axis=1)
            self.pi = np.exp(Mr + self.u[:, None] + self.v[None, :])  # [n, m] dense

        self.A, self.B = self.train(self.X, self.Z, (self.pi).T )

        # --------
       
        for i in range(self.numitr):
            A_old = self.A.copy()
            B_old = self.B.copy()

            Y = self.LM(self.X, self.A, self.B)               # [n, d]
            M = ot.dist(self.Z, Y)/scale                         # [n, m] dense

            
            # shape： (n, n) · (n, m) -> (n, m)
            Lpi = self.L.dot(self.pi)                          # [n, m] dense 
            G = 2.0 * self.lambda_lap * Lpi + M                    # [n, m] dense

            #  sinkhorn / sinkhorn_log
            if self.lambda_ent  >= 0.005:
                temp = ot.sinkhorn(self.p, self.q, G, reg=self.lambda_ent ,
                                method='sinkhorn', numItermax=200, warn=False)
            else:
                temp = ot.sinkhorn(self.p, self.q, G, reg=self.lambda_ent ,
                                method='sinkhorn_log', numItermax=200, warn=False)

            step = self.alpha / (i + 1.0)
            if step*np.max(np.abs(temp - self.pi)) < 1e-9:
                self.pi = temp
                print(f"Converged at iteration {i}")
                break
            # update
            self.pi = step * temp + (1.0 - step) * self.pi

            self.A, self.B = self.train(self.X, self.Z, (self.pi).T )
            self.A = step * self.A + (1.0 - step) * A_old
            self.B = step * self.B + (1.0 - step) * B_old

    def reconstruct(self):
       # y = self.RNAseq[self.col[self.k]].values.astype(float)  # (n,)
        #rec = self.pi.dot(y)                                    # (m,)
        #rec = rec / self.p                                      # divide by p_i
        return None

# Example usage:
# llot = LLOT('~/Data/dge_normalized.txt', '~/Data/spatial.txt', '~/Data/geometry.txt', k=0)
# llot.fit()
# rec =