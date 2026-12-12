"""Diagnóstico interno de Machine Learning para CrossSectionalVAE:
- Active Units (Burda et al., 2016): Cov_x(E_{q(z|x)}[z_d]) > delta
- Descomposición Rate-Distortion en validación (Alemi et al., 2018): Val MSE, Val KL, Val ELBO, Val R2

Evalúa k_z in {4, 6, 8, 10, 12, 16} sobre los 22 trimestres walk-forward causales
manteniendo hiperparámetros fijos ceteris paribus (sin Monte Carlo, sin HRP, sin Optuna).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("src"))

import numpy as np
import pandas as pd
import torch

from vae_hrp.config import (
    WINDOW_LENGTH_S,
    TEMPORAL_DECAY_GAMMA,
)
from vae_hrp.data.loader import load_price_data, prepare_log_returns
from vae_hrp.preprocessing.causal import build_loaders
from vae_hrp.models.vae import CrossSectionalVAE, compute_vae_loss
from vae_hrp.training.trainer import train_vae


def evaluate_vae_diagnostics(
    model: CrossSectionalVAE,
    val_loader: torch.utils.data.DataLoader,
    beta: float,
    device: torch.device,
) -> dict:
    """Calcula Active Units, MSE, KL, ELBO y R2 de reconstrucción en validación."""
    model.eval()
    all_mu = []
    all_log_var = []
    all_recon = []
    all_target = []

    total_elbo = 0.0
    total_mse = 0.0
    total_kld = 0.0
    n_batches = 0

    with torch.no_grad():
        for bx, by, _ in val_loader:
            bx, by = bx.to(device), by.to(device)
            recon, mu, log_var = model(bx)
            elbo, mse, kld = compute_vae_loss(
                recon, by, mu, log_var, beta=beta, sample_weights=None
            )
            total_elbo += elbo.item()
            total_mse += mse.item()
            total_kld += kld.item()
            n_batches += 1

            # Aplanar (batch, S, dim) -> (batch * S, dim)
            all_mu.append(mu.reshape(-1, mu.shape[-1]).cpu().numpy())
            all_log_var.append(log_var.reshape(-1, log_var.shape[-1]).cpu().numpy())
            all_recon.append(recon.reshape(-1, recon.shape[-1]).cpu().numpy())
            all_target.append(by.reshape(-1, by.shape[-1]).cpu().numpy())

    mu_mat = np.concatenate(all_mu, axis=0)
    log_var_mat = np.concatenate(all_log_var, axis=0)
    recon_mat = np.concatenate(all_recon, axis=0)
    target_mat = np.concatenate(all_target, axis=0)

    # Active Units (Burda et al., 2016): Var_x(E_{q(z|x)}[z_d]) > delta
    mu_var = np.var(mu_mat, axis=0, ddof=1)
    au_001 = int(np.sum(mu_var > 0.01))
    au_005 = int(np.sum(mu_var > 0.05))
    au_010 = int(np.sum(mu_var > 0.10))

    # KL por dimensión (nats promedio por dimensión latente)
    kl_per_dim = -0.5 * np.mean(
        1.0 + log_var_mat - (mu_mat ** 2) - np.exp(log_var_mat), axis=0
    )
    total_kl_nats = float(np.sum(kl_per_dim))
    au_kl_001 = int(np.sum(kl_per_dim > 0.01))

    # R2 de reconstrucción fuera de muestra (validación)
    ss_res = np.sum((target_mat - recon_mat) ** 2)
    ss_tot = np.sum((target_mat - np.mean(target_mat, axis=0)) ** 2)
    val_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "val_elbo": total_elbo / max(1, n_batches),
        "val_mse": total_mse / max(1, n_batches),
        "val_kld_mean": total_kld / max(1, n_batches),
        "val_kl_total_nats": total_kl_nats,
        "val_r2": val_r2,
        "au_var_001": au_001,
        "au_var_005": au_005,
        "au_var_010": au_010,
        "au_kl_001": au_kl_001,
        "au_ratio_001": au_001 / mu_mat.shape[1],
        "mean_mu_var": float(np.mean(mu_var)),
        "min_mu_var": float(np.min(mu_var)),
        "max_mu_var": float(np.max(mu_var)),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Ejecutando diagnóstico Active Units + Rate-Distortion en: {device}")

    prices = load_price_data("Data/NUAM_CleanData (1).xlsx")
    returns_df, _ = prepare_log_returns(prices)
    num_assets = returns_df.shape[1]

    latent_dims = [4, 6, 8, 10, 12, 16]
    min_train_quarters = 5
    epochs = 35
    batch_size = 64
    lr = 1e-3
    weight_decay = 1e-5
    beta = 2e-4
    dropout_rate = 0.15
    patience = 5

    quarters = pd.date_range(returns_df.index[0], returns_df.index[-1], freq="QS")
    valid_q_indices = list(range(min_train_quarters, len(quarters) - 1))

    rows = []
    for q_idx in valid_q_indices:
        test_start = quarters[q_idx]
        test_end = quarters[q_idx + 1]
        train_df = returns_df.loc[:test_start].iloc[:-1]
        test_df = returns_df.loc[test_start:test_end]
        if len(test_df) == 0:
            continue

        train_loader, val_loader, _, _ = build_loaders(
            train_df,
            S=WINDOW_LENGTH_S,
            batch_size=batch_size,
            val_frac=0.15,
            gamma=TEMPORAL_DECAY_GAMMA,
        )

        for kz in latent_dims:
            torch.manual_seed(1000 + kz * 100 + q_idx)
            model = CrossSectionalVAE(
                num_assets=num_assets,
                latent_dim=kz,
                dropout_rate=dropout_rate,
            )
            train_vae(
                model,
                train_loader,
                val_loader,
                epochs=epochs,
                lr=lr,
                weight_decay=weight_decay,
                beta=beta,
                patience=patience,
                device=device,
            )
            diag = evaluate_vae_diagnostics(model, val_loader, beta=beta, device=device)
            diag["q_idx"] = q_idx
            diag["kz"] = kz
            rows.append(diag)

        print(f"  Trimestre q={q_idx:2d} completado.")

    df_folds = pd.DataFrame(rows)
    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    df_folds.to_csv(out_dir / "active_units_per_fold.csv", index=False)

    summary = (
        df_folds.groupby("kz")
        .agg(
            val_mse_mean=("val_mse", "mean"),
            val_mse_std=("val_mse", "std"),
            val_r2_mean=("val_r2", "mean"),
            val_kl_nats_mean=("val_kl_total_nats", "mean"),
            val_elbo_mean=("val_elbo", "mean"),
            au_var_001_mean=("au_var_001", "mean"),
            au_var_005_mean=("au_var_005", "mean"),
            au_var_010_mean=("au_var_010", "mean"),
            au_kl_001_mean=("au_kl_001", "mean"),
            au_ratio_001_mean=("au_ratio_001", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "active_units_summary.csv", index=False)

    print("\n" + "=" * 105)
    print("RESUMEN DIAGNÓSTICO ML: ACTIVE UNITS (BURDA ET AL., 2016) & RATE-DISTORTION (ALEMI ET AL., 2018)")
    print("=" * 105)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
