"""Lasso: 0.5*||Ax-b||^2 + lam*||x||_1. 仅依赖 NumPy。"""
import time
import numpy as np


def soft_threshold(z, threshold):
    """软阈值，逐个分量向零收缩。"""
    return np.sign(z) * np.maximum(np.abs(z) - threshold, 0.0)


def certificate(A, b, x, lam):
    """同时计算原始目标、对偶下界、间隙和 KKT 残差。"""
    r = A @ x - b
    gradient = A.T @ r
    primal = float(0.5 * (r @ r) + lam * np.abs(x).sum())
    # x_i != 0: g_i + lam*sign(x_i)=0; x_i=0: |g_i|<=lam。
    violations = np.maximum(np.abs(gradient) - lam, 0.0)
    active = x != 0.0  # 这是优化条件，不能用绘图用的阈值改写。
    violations[active] = np.abs(gradient[active] + lam * np.sign(x[active]))
    # 对偶变量的符号约定为 u=b-Ax；缩放使 ||A.T u||_inf <= lam。
    scale = max(1.0, float(np.max(np.abs(gradient))) / lam) * (1.0 + 1e-12)
    u = -r / scale
    dual = float(b @ u - 0.5 * (u @ u))
    gap = primal - dual
    return {
        "objective": primal, "dual_lower_bound": dual, "duality_gap": gap,
        "relative_gap": gap / max(1.0, abs(primal)),
        "kkt_inf": float(np.max(violations)),
        "dual_feasibility_violation": max(0.0, float(np.max(np.abs(A.T @ u))) - lam),
    }


def solve_ista(A, b, lam, step_factor=1.0, max_iter=30000,
               gap_tolerance=1e-8, kkt_tolerance=1e-6, x0=None):
    """固定步长近端梯度法（ISTA），x0 可用于调试初值影响。"""
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    if A.ndim != 2 or b.shape != (A.shape[0],) or A.size == 0:
        raise ValueError("A 必须为非空二维矩阵，b 长度必须等于 A 的行数。")
    if not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError("输入不能包含 NaN 或无穷大。")
    if not np.isfinite(lam) or lam <= 0 or not 0 < step_factor <= 1:
        raise ValueError("要求 lam>0，且 0<step_factor<=1，以保证步长不超过 1/L。")
    if max_iter < 1 or gap_tolerance <= 0 or kkt_tolerance <= 0:
        raise ValueError("迭代上限和容许误差必须为正。")
    L = float(np.linalg.norm(A, 2) ** 2)
    # A=0 时唯一最优解为零（lam>0），任意正步长均可。
    alpha = step_factor / L if L > 0 else 1.0
    x = np.zeros(A.shape[1]) if x0 is None else np.array(x0, dtype=float, copy=True)
    if x.shape != (A.shape[1],) or not np.isfinite(x).all():
        raise ValueError("初值 x0 的维数或数值不合法。")
    history = []
    start = time.perf_counter()
    for k in range(max_iter + 1):
        # 断点 1：观察当前预测误差及梯度。
        gradient = A.T @ (A @ x - b)
        z = x - alpha * gradient
        # 断点 2：比较 z 和软阈值后的 x_new。
        x_new = soft_threshold(z, alpha * lam)
        cert = certificate(A, b, x, lam)
        pg_norm = float(np.linalg.norm((x - x_new) / alpha))
        history.append({"iteration": k, **cert, "pg_norm": pg_norm})
        if cert["relative_gap"] <= gap_tolerance and cert["kkt_inf"] <= kkt_tolerance:
            converged = True
            break
        if k == max_iter:
            converged = False
            break
        # 断点 3：这里保存本次更新，进入下一轮。
        x = x_new
    return x, history, {**cert, "iterations": k, "converged": converged,
                        "L": L, "step_size": alpha, "pg_norm": pg_norm,
                        "seconds": time.perf_counter() - start}


def solve_coordinate_descent(A, b, lam, max_sweeps=30000):
    """独立交叉验证：逐坐标精确最小化，不调用 ISTA。"""
    x = np.zeros(A.shape[1])
    residual = b.copy()
    norms = np.sum(A * A, axis=0)
    for sweep in range(max_sweeps):
        for j in range(A.shape[1]):
            if norms[j] == 0:
                continue
            partial = residual + A[:, j] * x[j]
            x[j] = soft_threshold(A[:, j] @ partial, lam) / norms[j]
            residual = partial - A[:, j] * x[j]
        cert = certificate(A, b, x, lam)
        if cert["relative_gap"] <= 1e-11 and cert["kkt_inf"] <= 1e-8:
            return x, {**cert, "sweeps": sweep + 1}
    raise RuntimeError("坐标下降未达到验证精度，请检查数据或增加迭代上限。")
