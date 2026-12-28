# 用近端梯度法求解 Lasso

*Solving Lasso Regression with the Proximal Gradient Method (ISTA)*

在 80 次带噪观测中，能否从 160 个候选变量里找出真正起作用的 10 个？这个 NumPy 实验用近端梯度法（ISTA）求解 Lasso，并分别检查变量选择效果和目标值的最优性。

[阅读完整推导和实验报告（PDF）](report/Lasso.pdf) · [查看求解器](solver.py) · [查看验证方法](verify.py)

![真实系数与 Lasso 估计系数对比](figures/coefficients.png)

默认主实验找到了全部 10 个有效变量，同时多选了 1 个。图中蓝色表示生成数据时设置的系数，橙色表示估计值。部分橙色线段更短，反映了正则项对系数的收缩作用。

## 复现实验

使用 Python 3.10 或更高版本。在项目目录中依次运行以下命令。

```bash
python -m pip install -r requirements.txt
python debug_example.py
python run_experiments.py
python verify.py
```

第一段示例打印两变量问题的前五次更新，最终解应接近 `[2, -1.75]`。正式实验自动生成数据，无需下载数据集。验证脚本逐项输出 PASS 或 FAIL，若任一检查失败，程序以非零状态退出。

运行后在 `results/` 查看 `summary.csv`、各组的 `history_*.csv` 和 `verification.json`。重复运行会覆盖同名结果。仓库里的图片和 PDF 展示默认实验，修改参数后不会自动更新。

## 算法

目标函数采用未除以样本数的平方误差。

$$
\min_x\; \tfrac12\|Ax-b\|_2^2+\lambda\|x\|_1
$$

先沿误差项的负梯度走一步，再将每个分量向零收缩。默认步长为 $\alpha=1/\|A\|_2^2$。

```python
z = x - alpha * (A.T @ (A @ x - b))
x_new = np.sign(z) * np.maximum(np.abs(z) - alpha * lam, 0.0)
```

## 收敛与验证

![目标函数值随迭代下降](figures/convergence.png)

[实验配置](config.json) 固定随机种子为 20261127，各列归一化到单位长度。噪声标准差为 0.03。以 $\lambda_{\max}=\|A^T b\|_\infty$ 为参照，主实验取其 5%。

| 主实验指标 | 结果 |
| --- | ---: |
| 更新次数 | 245 |
| 目标函数值 | 4.762488052 |
| 原始与对偶目标值之差 | 4.39 × 10⁻⁸ |
| KKT 最大残差 | 2.53 × 10⁻⁹ |
| 系数相对恢复误差 | 9.34% |

![对偶间隙和 KKT 残差的变化](figures/certificate.png)

对偶间隙给出目标值误差的上界。即使目标值已经接近最优，噪声和正则化仍会使估计系数偏离生成数据时的真实值。为进一步核对实现，程序还用坐标下降求解同一问题，并在另一个已知唯一最优解的例子上检查系数误差。

可以在 `config.json` 中把 `noise_std` 从 0.03 改到 0.1，再运行最后两条命令，比较误选数和恢复误差。以上数值来自单次模拟，浮点运算环境可能影响末位数字。


## AI 辅助说明 / AI Assistance

本项目源于最优化方法课程的学习与实践。在完成过程中，
使用了 OpenAI ChatGPT 和 Codex 辅助理解数学概念、
推导算法、设计数值实验、编写及调试代码，以及整理研究报告。

项目中的实验结果均由程序实际运行得到，
相关代码与验证方法已提供，便于复现和进一步学习。

This project was developed as part of my study of
optimization methods. OpenAI ChatGPT and Codex assisted
with mathematical explanations, algorithm derivation,
experimental design, code implementation, debugging,
and report preparation.

All numerical results were obtained through actual
program execution.
