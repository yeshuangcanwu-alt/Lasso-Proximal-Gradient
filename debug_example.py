"""与教学中的两变量例子对应，可单步运行，不覆盖正式实验。"""
import numpy as np
from solver import soft_threshold, certificate, solve_ista

A = np.diag([1.0, 2.0])
b = np.array([3.0, -4.0])
lam = 1.0
alpha = 0.1  # 保留手算例子的步长；正式实验使用 1/L。
x = np.zeros(2)
for k in range(5):
    gradient = A.T @ (A @ x - b)
    z = x - alpha * gradient
    x_new = soft_threshold(z, alpha * lam)
    print(f"step {k+1}: x={x}, gradient={gradient}, z={z}, x_new={x_new}")
    x = x_new

x, history, info = solve_ista(A, b, lam)
print("ISTA:", x)
print("Known answer:", np.array([2., -1.75]))
print("Certificate:", certificate(A, b, x, lam))
assert np.linalg.norm(x - [2., -1.75]) < 1e-6
