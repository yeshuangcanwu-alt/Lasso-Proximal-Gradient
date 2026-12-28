"""独立读取已保存结果验证；失败抛异常并返回非零退出码。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from solver import solve_ista, certificate, soft_threshold

ROOT = Path(__file__).resolve().parent


def main(output=None):
    out = Path(output or ROOT / "results")
    checks = []

    def check(name, condition, detail):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    data = np.load(out / "data.npz")
    A, b = data["A"], data["b"]
    check("数据文件校验", hashlib.sha256((out / "data.npz").read_bytes()).hexdigest() == summary["data_sha256"], "SHA-256 与本轮运行记录一致")
    check("数据生成关系", np.allclose(b, A@data["x_true"]+data["noise"]), "b=A*x_true+noise")
    check("软阈值边界", np.allclose(soft_threshold(np.array([-2.,-1.,0.,1.,2.]),1.), [-1.,0.,0.,0.,1.]), "包含正负阈值和零点")
    xT, _, _ = solve_ista(np.diag([1.,2.]), np.array([3.,-4.]), 1.)
    error = float(np.linalg.norm(xT-np.array([2.,-1.75])))
    check("手算例子", error < 1e-6, f"与 (2,-1.75) 的误差={error:.3e}")
    v = np.linspace(-0.5, 0.5, A.shape[1])
    direction = np.sin(np.arange(A.shape[1])+1)
    eps = 1e-6
    g = lambda z: 0.5*np.linalg.norm(A@z-b)**2
    fd = (g(v+eps*direction)-g(v-eps*direction))/(2*eps)
    exact = direction@(A.T@(A@v-b))
    check("梯度有限差分", abs(fd-exact) <= 1e-5*max(1.,abs(exact)), f"方向导数差={abs(fd-exact):.3e}")
    for row in summary["experiments"]:
        ratio = row["lambda_ratio"]
        x = np.load(out / f"solution_{ratio:g}.npy")
        cert = certificate(A,b,x,row["lambda"])
        check(f"最优性证书 ratio={ratio:g}",
              cert["relative_gap"] <= summary["config"]["gap_tolerance"] and
              cert["kkt_inf"] <= summary["config"]["kkt_tolerance"] and
              cert["duality_gap"] >= -1e-10*max(1.,cert["objective"]) and
              cert["dual_feasibility_violation"] <= 1e-10,
              f"gap={cert['duality_gap']:.3e}, KKT={cert['kkt_inf']:.3e}")
        with open(out / f"history_{ratio:g}.csv", encoding="utf-8-sig") as f:
            objectives = np.array([float(r["objective"]) for r in csv.DictReader(f)])
        increase = float(np.max(np.diff(objectives))) if len(objectives)>1 else 0.
        check(f"目标函数下降 ratio={ratio:g}", increase <= 1e-10*max(1., objectives[0]), f"最大相邻增量={increase:.3e}")
        if ratio >= 1:
            check("大正则化得到零解", np.max(np.abs(x)) <= 1e-10, "lambda>=||A.T*b||_inf")
    k = np.load(out / "known_optimum.npz")
    target_cert = certificate(k["A"],k["b"],k["x_star"],float(k["lam"]))
    known_error = float(np.linalg.norm(k["x"]-k["x_star"]))
    check("构造解满足精确最优条件", target_cert["kkt_inf"]<1e-10 and np.linalg.matrix_rank(k["A"])==25, f"KKT={target_cert['kkt_inf']:.3e}; A 列满秩，解唯一")
    check("算法逼近已知最优解", known_error<1e-5, f"系数误差={known_error:.3e}")
    main_row = summary["main"]
    cd = np.load(out / "coordinate_descent.npy")
    cd_cert = certificate(A,b,cd,main_row["lambda"])
    objective_diff = abs(cd_cert["objective"]-main_row["objective"])
    check("独立坐标下降交叉验证", cd_cert["relative_gap"]<1e-10 and objective_diff<1e-6*max(1.,main_row["objective"]), f"目标值差={objective_diff:.3e}")
    passed = all(c["passed"] for c in checks)
    (out/"verification.json").write_text(json.dumps({"passed":passed,"checks":checks},ensure_ascii=False,indent=2),encoding="utf-8")
    for c in checks:
        print(("PASS " if c["passed"] else "FAIL ")+c["check"]+": "+c["detail"])
    if not passed:
        raise AssertionError("验证未全部通过，详见 results/verification.json")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    main(parser.parse_args().results)
