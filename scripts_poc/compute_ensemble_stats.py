import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


def compute_subset_metrics(members: np.ndarray, truth: np.ndarray, mask: np.ndarray | None) -> dict:
    # members: (M, C, H, W) float64, truth: (C, H, W) float64, mask: (C, H, W) bool or None
    M = members.shape[0]
    mean = members.mean(axis=0)
    var = members.var(axis=0, ddof=1)
    std = np.sqrt(var)
    err = mean - truth
    sqerr = err ** 2
    member_sqerr_mean = ((members - truth[None]) ** 2).mean(axis=0)

    if mask is not None:
        m_vals = members[:, mask]     # (M, N_sc)
        t_vals = truth[mask]
        mean_v = mean[mask]
        var_v = var[mask]
        std_v = std[mask]
        err_v = err[mask]
        sqerr_v = sqerr[mask]
        mmse_v = member_sqerr_mean[mask]
    else:
        m_vals = members.reshape(M, -1)
        t_vals = truth.reshape(-1)
        mean_v = mean.reshape(-1)
        var_v = var.reshape(-1)
        std_v = std.reshape(-1)
        err_v = err.reshape(-1)
        sqerr_v = sqerr.reshape(-1)
        mmse_v = member_sqerr_mean.reshape(-1)

    n_sc = int(t_vals.size)
    truth_rms = float(np.sqrt(np.mean(t_vals ** 2)))
    rel_l2 = float(np.linalg.norm(err_v) / np.linalg.norm(t_vals))
    mean_var = float(np.mean(var_v))
    mean_mse = float(np.mean(sqerr_v))
    rmse = float(np.sqrt(mean_mse))
    rms_std = float(np.sqrt(mean_var))
    member_mean_mse = float(np.mean(mmse_v))
    decomp_err = float(abs(member_mean_mse - (((M - 1) / M) * mean_var + mean_mse)))

    q05, q95 = np.quantile(m_vals, [0.05, 0.95], axis=0)
    cov90 = float(np.mean((t_vals >= q05) & (t_vals <= q95)))

    m_rel = np.linalg.norm(m_vals - t_vals[None], axis=1) / np.linalg.norm(t_vals)
    q_rel = {
        "min": float(np.min(m_rel)),
        "p50": float(np.quantile(m_rel, 0.50)),
        "p90": float(np.quantile(m_rel, 0.90)),
        "p99": float(np.quantile(m_rel, 0.99)),
        "max": float(np.max(m_rel)),
    }

    order = np.argsort(var_v, kind="mergesort")
    bins = []
    for idx_bin in np.array_split(order, 10):
        bv = float(np.mean(var_v[idx_bin]))
        bm = float(np.mean(sqerr_v[idx_bin]))
        bs = float(np.sqrt(bv))
        br = float(np.sqrt(bm))
        bins.append({
            "n": int(idx_bin.size),
            "variance": bv,
            "mean_squared_error": bm,
            "std": bs,
            "rmse": br,
            "mse_to_var": float(bm / bv) if bv > 0 else float("nan"),
            "rmse_to_std": float(br / bs) if bs > 0 else float("nan"),
        })

    top_k = max(1, int(np.ceil(0.01 * n_sc)))
    top1_share = float(np.sum(np.sort(var_v)[-top_k:]) / np.sum(var_v))

    return {
        "relative_l2": rel_l2,
        "truth_rms": truth_rms,
        "mean_variance": mean_var,
        "mean_squared_error": mean_mse,
        "rmse": rmse,
        "rms_ensemble_std": rms_std,
        "mse_to_variance_ratio": float(mean_mse / mean_var),
        "rmse_to_rms_std_ratio": float(rmse / rms_std),
        "member_mean_mse": member_mean_mse,
        "decomposition_error": decomp_err,
        "spatial_mean_signed_error": float(np.mean(err_v)),
        "central_90pct_ensemble_coverage": cov90,
        "variance_vs_squared_error": {
            "pearson": float(pearsonr(var_v, sqerr_v).statistic),
            "spearman": float(spearmanr(var_v, sqerr_v).statistic),
        },
        "std_vs_absolute_error": {
            "pearson": float(pearsonr(std_v, np.abs(err_v)).statistic),
            "spearman": float(spearmanr(std_v, np.abs(err_v)).statistic),
        },
        "top_1pct_variance_share": top1_share,
        "member_relative_l2_quantiles": q_rel,
        "binned_spread_error": bins,
        "n_scalars": n_sc,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=Path, required=True)
    p.add_argument("--stats_name", type=str, required=True)
    args = p.parse_args()

    ref = np.load(args.exp_dir / "reference.npz", allow_pickle=False)
    truth = ref["truth_xyz"].astype(np.float64)
    vis = ref["visible_mask"].astype(bool)
    x = ref["x"].astype(np.float64)
    y = ref["y"].astype(np.float64)

    paths = sorted((args.exp_dir / "members").glob("member_*.npz"))
    assert len(paths) == 100, f"Expected 100 members, got {len(paths)}"
    members = []
    seeds = []
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            members.append(d["xyz"].astype(np.float64))
            seeds.append(int(d["seed"]))
    members = np.stack(members, axis=0)
    seeds = np.asarray(seeds, dtype=np.int64)
    assert np.isfinite(members).all()

    mean = members.mean(axis=0)
    variance = members.var(axis=0, ddof=1)
    std = np.sqrt(variance)
    error = mean - truth

    np.savez_compressed(
        args.exp_dir / args.stats_name,
        mean=mean,
        variance=variance,
        std=std,
        error=error,
        truth=truth,
        visible_mask=vis,
        x=x,
        y=y,
        effective_seeds=seeds,
    )

    miss_xyz = np.broadcast_to(~vis[None], truth.shape)
    summary = {
        "source": str(ref["source"]),
        "frame": int(ref["frame_1based"]),
        "time_s": int(round(float(ref["time_s"]))),
        "n_members": int(len(paths)),
        "visible_nodes": int(vis.sum()),
        "missing_nodes": {
            "xyz": compute_subset_metrics(members, truth, miss_xyz),
            "z": compute_subset_metrics(members[:, 2:3], truth[2:3], ~vis[None]),
        },
        "full_grid": {
            "xyz": compute_subset_metrics(members, truth, None),
            "z": compute_subset_metrics(members[:, 2:3], truth[2:3], None),
        },
    }
    assert summary["missing_nodes"]["xyz"]["decomposition_error"] < 1e-18
    assert summary["missing_nodes"]["z"]["decomposition_error"] < 1e-18
    (args.exp_dir / "ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {args.stats_name} and ensemble_summary.json in {args.exp_dir}")
    for comp in ("xyz", "z"):
        c = summary["missing_nodes"][comp]
        print(
            f"  missing[{comp}]: rel_l2={c['relative_l2']:.4f}, mean_var={c['mean_variance']:.3e}, "
            f"mean_mse={c['mean_squared_error']:.3e}, MSE/Var={c['mse_to_variance_ratio']:.3f}, "
            f"RMSE/STD={c['rmse_to_rms_std_ratio']:.3f}, cov90={c['central_90pct_ensemble_coverage']:.3f}, "
            f"spearman={c['variance_vs_squared_error']['spearman']:.3f}, p50={c['member_relative_l2_quantiles']['p50']:.4f}"
        )


if __name__ == "__main__":
    main()
