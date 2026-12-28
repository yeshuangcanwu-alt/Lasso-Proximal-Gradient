"""生成可复现数据并运行实验：python run_experiments.py --config config.json。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from solver import solve_ista, solve_coordinate_descent, certificate

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(config_path=None, output=None):
    config_path = Path(config_path or ROOT / "config.json")
    out = Path(output or ROOT / "results")
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    m, n, s = cfg["samples"], cfg["features"], cfg["nonzero"]
    if not (m >= 2 and n >= 1 and 1 <= s <= n) or cfg["noise_std"] < 0:
        raise ValueError("要求 m>=2，n>=1，1<=nonzero<=n，noise_std>=0。")
    if cfg["main_lambda_ratio"] not in cfg["lambda_ratios"] or any(t <= 0 for t in cfg["lambda_ratios"]):
        raise ValueError("所有 lambda_ratios 必须为正，并包含 main_lambda_ratio。")
    rng = np.random.default_rng(cfg["seed"])
    A = rng.normal(size=(m, n))
    A /= np.linalg.norm(A, axis=0)  # 各列长度为 1，避免惩罚的尺度不公平。
    x_true = np.zeros(n)
    support = rng.choice(n, s, replace=False)
    x_true[support] = rng.choice([-1.0, 1.0], size=s) * rng.uniform(1.5, 3.5, size=s)
    noise = rng.normal(0.0, cfg["noise_std"], m)
    b = A @ x_true + noise
    np.savez(out / "data.npz", A=A, b=b, x_true=x_true, noise=noise)
    for name, array in [("A", A), ("b", b), ("x_true", x_true)]:
        np.savetxt(out / (name + ".csv"), array, delimiter=",", fmt="%.17g")
    lambda_max = float(np.max(np.abs(A.T @ b)))
    options = {k: cfg[k] for k in ["step_factor", "max_iter", "gap_tolerance", "kkt_tolerance"]}
    rows = []
    for ratio in cfg["lambda_ratios"]:
        lam = ratio * lambda_max
        x, history, info = solve_ista(A, b, lam, **options)
        predicted = np.abs(x) > 1e-6  # 仅用于报告非零个数，不用于 KKT。
        actual = x_true != 0
        tp = int(np.sum(predicted & actual))
        row = {"lambda_ratio": ratio, "lambda": lam, **info,
               "nonzero_count": int(predicted.sum()), "true_positive": tp,
               "false_positive": int(np.sum(predicted & ~actual)),
               "missed": int(np.sum(~predicted & actual)),
               "relative_recovery_error": float(np.linalg.norm(x-x_true)/np.linalg.norm(x_true)),
               "training_rmse": float(np.linalg.norm(A@x-b)/np.sqrt(m))}
        rows.append(row)
        np.save(out / f"solution_{ratio:g}.npy", x)
        write_csv(out / f"history_{ratio:g}.csv", history)
        print(f"ratio={ratio:g}, iterations={info['iterations']}, gap={info['duality_gap']:.3e}, KKT={info['kkt_inf']:.3e}, converged={info['converged']}")
    main_row = next(r for r in rows if r["lambda_ratio"] == cfg["main_lambda_ratio"])
    x_main = np.load(out / f"solution_{cfg['main_lambda_ratio']:g}.npy")
    x_cd, cd_info = solve_coordinate_descent(A, b, main_row["lambda"])
    np.save(out / "coordinate_descent.npy", x_cd)
    comparison = {**cd_info,
                  "objective_difference": abs(main_row["objective"] - cd_info["objective"]),
                  "coefficient_difference_l2": float(np.linalg.norm(x_main - x_cd))}

    # 第二实验：先设计最优解，再用 KKT 条件构造 b。
    known_rng = np.random.default_rng(cfg["seed"] + 1)
    AK = known_rng.normal(size=(60, 25))
    AK /= np.linalg.norm(AK, axis=0)
    target = np.zeros(25)
    target[[1, 5, 9, 17, 22]] = [2.0, -1.5, 3.0, -2.5, 1.0]
    subgradient = known_rng.uniform(-0.7, 0.7, 25)
    active = target != 0
    subgradient[active] = np.sign(target[active])
    known_lam = 0.2
    r_star = np.linalg.lstsq(AK.T, -known_lam * subgradient, rcond=None)[0]
    bK = AK @ target - r_star
    xK, hK, iK = solve_ista(AK, bK, known_lam, **options)
    np.savez(out / "known_optimum.npz", A=AK, b=bK, x_star=target, x=xK, lam=known_lam, subgradient=subgradient)
    write_csv(out / "history_known.csv", hK)
    known = {**iK, "lambda": known_lam, "rank": int(np.linalg.matrix_rank(AK)),
             "target_kkt_inf": certificate(AK, bK, target, known_lam)["kkt_inf"],
             "coefficient_error_l2": float(np.linalg.norm(xK-target)),
             "target_objective": certificate(AK, bK, target, known_lam)["objective"]}
    summary = {"config": cfg, "numpy_version": np.__version__, "lambda_max": lambda_max,
               "experiments": rows, "main": main_row, "coordinate_descent": comparison,
               "known_optimum": known, "data_sha256": hashlib.sha256((out / "data.npz").read_bytes()).hexdigest()}
    write_csv(out / "summary.csv", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if not all(r["converged"] for r in rows) or not known["converged"]:
        raise RuntimeError("有实验未收敛。结果已保存，但不能作为验证通过的报告；请调整配置。")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    main(args.config, args.output)
