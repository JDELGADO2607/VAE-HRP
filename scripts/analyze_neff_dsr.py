"""Cálculo del Número Efectivo de Ensayos Independientes (N_eff) y DSR ajustado
siguiendo a López de Prado & Lewis (2019) y Bailey & López de Prado (2014).

Reconstruye las series diarias OOS de las N=31 estrategias desde la caché de
matrices de covarianza en artifacts/covariances/ (sin reentrenar ningún VAE)
y compara el DSR bajo:
  1. N = 31 (cota conservadora bruta, asumiendo independencia)
  2. N_eff (ONC: Optimal Number of Clusters vía Silhouette quality score, López de Prado & Lewis 2019)
  3. N_eff (Fórmula cerrada por correlación media: rho_bar + (1 - rho_bar) * N)
  4. N_eff (Participation Ratio espectral: N^2 / Tr(C^2))
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("src"))

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import norm

from vae_hrp.config import TRADING_DAYS
from vae_hrp.data.loader import load_price_data, prepare_log_returns
from vae_hrp.experiments.ablation import run_ablation_grid


def silhouette_samples_from_dist(dist_mat: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Calcula el coeficiente de silueta exacto para cada observación dada una matriz de distancias."""
    n = len(labels)
    s = np.zeros(n, dtype=float)
    unique_clusters = np.unique(labels)
    if len(unique_clusters) < 2:
        return s

    for i in range(n):
        ci = labels[i]
        same_mask = (labels == ci)
        same_mask[i] = False
        if np.sum(same_mask) == 0:
            s[i] = 0.0
            continue
        a_i = float(np.mean(dist_mat[i, same_mask]))

        b_i = np.inf
        for cj in unique_clusters:
            if cj == ci:
                continue
            other_mask = (labels == cj)
            d_other = float(np.mean(dist_mat[i, other_mask]))
            if d_other < b_i:
                b_i = d_other

        denom = max(a_i, b_i)
        s[i] = (b_i - a_i) / denom if denom > 1e-12 else 0.0
    return s


def compute_onc_clusters(corr_df: pd.DataFrame, max_k: int = 12):
    """Implementa ONC (Optimal Number of Clusters, López de Prado & Lewis, 2019)
    maximizando el quality score q = E[S] / Std(S) sobre la matriz de distancias.
    """
    corr = np.clip(corr_df.values, -1.0, 1.0)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")

    best_k = 2
    best_q = -np.inf
    best_labels = None
    best_sil_mean = 0.0
    history = []

    upper_k = min(max_k, corr.shape[0] - 1)
    for k in range(2, upper_k + 1):
        labels = fcluster(Z, t=k, criterion="maxclust")
        sil = silhouette_samples_from_dist(dist, labels)
        sil_mean = float(np.mean(sil))
        sil_std = float(np.std(sil, ddof=1))
        q_score = sil_mean / sil_std if sil_std > 1e-12 else sil_mean
        history.append({"K": k, "sil_mean": sil_mean, "sil_std": sil_std, "q_score": q_score})
        if q_score > best_q:
            best_q = q_score
            best_k = k
            best_labels = labels
            best_sil_mean = sil_mean

    return best_k, best_labels, best_q, best_sil_mean, pd.DataFrame(history)


def dsr_with_neff(
    observed_sr_ann: float,
    sr_std_ann: float,
    n_eff: float,
    n_samples: int,
    skewness: float,
    kurtosis: float,
    trading_days: int = TRADING_DAYS,
):
    """Calcula DSR y SR_0^* dado un número efectivo de ensayos n_eff y desviación transversal."""
    em = 0.57721566490153286
    if n_eff <= 1.0:
        sr_star_ann = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / n_eff))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_eff * np.e)))
        sr_star_ann = sr_std_ann * ((1.0 - em) * z1 + em * z2)

    sr_d = observed_sr_ann / np.sqrt(trading_days)
    sr_star_d = sr_star_ann / np.sqrt(trading_days)
    denom_inner = 1.0 - skewness * sr_d + ((kurtosis - 1.0) / 4.0) * (sr_d ** 2)
    denom = np.sqrt(max(denom_inner, 1e-12) / (n_samples - 1))
    z_stat = (sr_d - sr_star_d) / denom
    return float(norm.cdf(z_stat)), float(sr_star_ann)


def main():
    prices = load_price_data("Data/NUAM_CleanData (1).xlsx")
    returns_df, _ = prepare_log_returns(prices)

    # Usa la caché existente en artifacts/covariances/ (sin reentrenar VAEs)
    ablation_out = run_ablation_grid(
        returns_df=returns_df,
        latent_dims=[4, 6, 8, 10, 12, 16],
        linkages=["ward", "average", "complete", "single"],
        force_recompute=False,
    )
    results_df = ablation_out["results_df"]
    oos_dict = ablation_out["oos_returns_dict"]

    oos_df = pd.DataFrame(oos_dict)
    T_samples, N_raw = oos_df.shape
    corr_df = oos_df.corr()

    # Correlación media fuera de la diagonal
    triu_idx = np.triu_indices(N_raw, k=1)
    off_diag = corr_df.values[triu_idx]
    rho_bar = float(np.mean(off_diag))
    rho_min = float(np.min(off_diag))
    rho_max = float(np.max(off_diag))

    # 1. N_eff fórmula cerrada (López de Prado): rho_bar + (1 - rho_bar) * N
    n_eff_corr = rho_bar + (1.0 - rho_bar) * N_raw

    # 2. N_eff Participation Ratio espectral: N^2 / Tr(C^2)
    eigvals = np.linalg.eigvalsh(corr_df.values)
    n_eff_pr = float((np.sum(eigvals) ** 2) / np.sum(eigvals ** 2))

    # 3. N_eff ONC (López de Prado & Lewis, 2019)
    n_eff_onc, labels_onc, q_onc, sil_onc, onc_hist = compute_onc_clusters(corr_df, max_k=12)

    # Varianza de Sharpes (bruta vs. entre clusters ONC)
    sr_std_raw = float(np.std(results_df["SR"].values, ddof=1))

    # Calcular Sharpe de cada cluster ONC (promedio equitativo de retornos del cluster)
    cluster_srs = []
    cluster_members = {}
    for c in sorted(np.unique(labels_onc)):
        cols = [col for col, lab in zip(oos_df.columns, labels_onc) if lab == c]
        cluster_members[int(c)] = cols
        # Sharpe medio de las estrategias del cluster (o portafolio agregado del cluster)
        c_ret = oos_df[cols].mean(axis=1)
        excess = c_ret - (0.0462 / TRADING_DAYS)
        c_sr = float((excess.mean() / excess.std(ddof=1)) * np.sqrt(TRADING_DAYS))
        cluster_srs.append(c_sr)
    sr_std_clusters = float(np.std(cluster_srs, ddof=1)) if len(cluster_srs) > 1 else sr_std_raw

    print("\n" + "=" * 95)
    print(f"ESTRUCTURA DE CORRELACIÓN DE LAS N={N_raw} ESTRATEGIAS OOS (T={T_samples} días)")
    print("=" * 95)
    print(f"  Correlación media entre estrategias (rho_bar): {rho_bar:.4f}  (min: {rho_min:.4f}, max: {rho_max:.4f})")
    print(f"  1) N bruto (independientes, conservador)     : {N_raw:.2f}")
    print(f"  2) N_eff (ONC, López de Prado & Lewis 2019)  : {n_eff_onc:.2f} clusters (Silhouette={sil_onc:.4f}, q={q_onc:.4f})")
    print(f"  3) N_eff (Correlación media rho_bar)         : {n_eff_corr:.2f}")
    print(f"  4) N_eff (Participation Ratio espectral)     : {n_eff_pr:.2f}")
    print(f"  Std(SR) entre las 31 estrategias             : {sr_std_raw:.4f}")
    print(f"  Std(SR) entre los {n_eff_onc} clusters ONC           : {sr_std_clusters:.4f}")

    print("\n--- Composición de Clusters ONC ---")
    for c, members in cluster_members.items():
        print(f"  Cluster {c} ({len(members)} estrategias): {members[:4]}{' ...' if len(members) > 4 else ''}")

    # Comparar DSR para las estrategias clave
    comp_rows = []
    for _, row in results_df.iterrows():
        dsr_raw, sr0_raw = dsr_with_neff(row["SR"], sr_std_raw, N_raw, T_samples, row["skewness"], row["kurtosis"])
        dsr_onc, sr0_onc = dsr_with_neff(row["SR"], sr_std_raw, n_eff_onc, T_samples, row["skewness"], row["kurtosis"])
        dsr_onc_c, sr0_onc_c = dsr_with_neff(row["SR"], sr_std_clusters, n_eff_onc, T_samples, row["skewness"], row["kurtosis"])
        dsr_corr, sr0_corr = dsr_with_neff(row["SR"], sr_std_raw, n_eff_corr, T_samples, row["skewness"], row["kurtosis"])
        dsr_pr, sr0_pr = dsr_with_neff(row["SR"], sr_std_raw, n_eff_pr, T_samples, row["skewness"], row["kurtosis"])

        comp_rows.append({
            "Portfolio": row["Portfolio"],
            "SR": row["SR"],
            "SR0_N31": sr0_raw,
            "DSR_N31": dsr_raw,
            "SR0_ONC": sr0_onc,
            "DSR_ONC": dsr_onc,
            "SR0_ONC_ClustStd": sr0_onc_c,
            "DSR_ONC_ClustStd": dsr_onc_c,
            "SR0_RhoBar": sr0_corr,
            "DSR_RhoBar": dsr_corr,
            "SR0_PR": sr0_pr,
            "DSR_PR": dsr_pr,
        })

    comp_df = pd.DataFrame(comp_rows)
    out_path = Path("artifacts") / "dsr_neff_comparison.csv"
    comp_df.to_csv(out_path, index=False)

    # Mostrar las estrategias clave
    key_strats = [
        "VAE-HRP (kz=8, ward)",
        "VAE-HRP (kz=8, average)",
        "VAE-HRP (kz=8, complete)",
        "VAE-HRP (kz=8, single)",
        "Classical HRP (ward)",
        "Classical HRP (average)",
        "Classical HRP (complete)",
        "Classical HRP (single)",
        "VAE Minimum Variance (kz=8)",
        "Classical Minimum Variance",
        "1/N Equal Weight",
    ]
    sub = comp_df[comp_df["Portfolio"].isin(key_strats)]
    print("\n" + "=" * 115)
    print("COMPARACIÓN DE DSR: N=31 BRUTO VS. N_EFF (ONC, CORRELACIÓN MEDIA Y PARTICIPATION RATIO)")
    print("=" * 115)
    cols_show = ["Portfolio", "SR", "DSR_N31", "DSR_ONC", "DSR_ONC_ClustStd", "DSR_RhoBar", "DSR_PR"]
    print(sub[cols_show].to_string(index=False))

    print("\nUmbrales SR_0^* anuales:")
    print(f"  N=31 bruto                : SR_0^* = {sub['SR0_N31'].iloc[0]:.4f}")
    print(f"  N_eff ONC ({n_eff_onc} clusters)   : SR_0^* = {sub['SR0_ONC'].iloc[0]:.4f} (con std de clusters: {sub['SR0_ONC_ClustStd'].iloc[0]:.4f})")
    print(f"  N_eff rho_bar ({n_eff_corr:.2f})     : SR_0^* = {sub['SR0_RhoBar'].iloc[0]:.4f}")
    print(f"  N_eff PR ({n_eff_pr:.2f})          : SR_0^* = {sub['SR0_PR'].iloc[0]:.4f}")


if __name__ == "__main__":
    main()
