# Shibuya-4D 计算方法

[返回使用指南](../README.md) · [文件与缓冲区格式](../TECHNICAL_SPEC.md)

以下公式概括随仓库提供的场景所用的离散方法，边界条件和数值限制见对应着色器。

## 1. 局部惯性浅水方程（LISFLOOD-FP · Bates et al. 2010 / de Almeida et al. 2012）

[通量更新](../src/shaders/swe_flux.wgsl) 和 [水深更新](../src/shaders/swe_depth.wgsl) 在 `2048 × 2048` 的交错网格上交替执行。每个单元的边长为 1 米。

$$
q_{i+1/2}^{t+\Delta t} = \frac{\theta q_{i+1/2}^{t} + \frac{1-\theta}{2}(q_{i-1/2}^{t} + q_{i+3/2}^{t}) - g h_{\text{flow}} \Delta t \frac{\eta_{i+1} - \eta_i}{\Delta x}}{1 + g \Delta t \, n^2 |q^*| / h_{\text{flow}}^{7/3}}
$$

$$
h_i^{t+\Delta t} = \max\left(0,\; h_i^t - \frac{\Delta t}{\Delta x}\left(q_{x,E} - q_{x,W} + q_{y,S} - q_{y,N}\right) + \left(R(t) - I_i - D_i\right)\Delta t\right)
$$

- 有效水面高程 $\eta_i = z_i + \Delta z_{\text{wall},i} + h_i$。半隐式处理曼宁摩阻可以减小浅水急流的数值振荡。
- 为避免单步抽干供水单元，求解器将每个面的流出通量限制为 $|q| \le 0.24 h_{\text{donor}} \Delta x / \Delta t$。

## 2. 城市风场格子玻尔兹曼方程（LBM D2Q9 + Smagorinsky LES）

[风场着色器](../src/shaders/lbm_step.wgsl) 在 `1024 × 1024` 的二维网格上执行迁移和碰撞。建筑采用半程反弹边界，入口使用 Zou–He 速度条件。

$$
f_q(\mathbf{x} + \mathbf{c}_q, t+1) = f_q(\mathbf{x}, t) - \frac{1}{\tau_{\text{eff}}}\left(f_q(\mathbf{x}, t) - f_q^{\text{eq}}(\rho, \mathbf{u})\right), \quad q \in \{0,\dots,8\}
$$

$$
\tau_{\text{eff}} = \frac{1}{2}\left(\tau_0 + \sqrt{\tau_0^2 + \frac{18\sqrt{2}\, C_s^2 \, \|\mathbf{\Pi}^{(1)}\|_F}{\rho}}\right), \quad \omega = \frac{\partial u_y}{\partial x} - \frac{\partial u_x}{\partial y}
$$

- 高度切片 $z_{\text{slice}} \in [2\text{m}, 200\text{m}]$ 实时按 $z_{\text{roof}} > z_{\text{dem}} + z_{\text{slice}}$ 合并 `bldg_mask.rg32f` 与 `editLayer.w` 动态更新建筑障碍掩膜。

## 3. GPU 流体丝带粒子平流（RK2 中点法）

[粒子平流着色器](../src/shaders/particle_advect.wgsl) 采样 `windFieldTex` 或 `sweState`。每个粒子占用 32 字节状态和 96 字节环形轨迹缓冲，共保存 6 个轨迹点。

$$
\mathbf{x}_{\text{mid}} = \mathbf{x}^n + \frac{\Delta t}{2}\mathbf{v}(\mathbf{x}^n), \qquad \mathbf{x}^{n+1} = \mathbf{x}^n + \Delta t\,\mathbf{v}(\mathbf{x}_{\text{mid}})
$$

## 4. 参考浸水图层的比对指标

[GPU 归约](../src/shaders/truth_compare.wgsl) 在非建筑单元上比较模拟最大水深与参考水深。TP 为命中，FP 为误报，FN 为漏报。计算 RMSE 时，分母取两张图中达到淹没阈值的单元并集大小。结果由 [TruthValidator](../src/engine/TruthValidator.ts) 读取。

$$
\text{CSI (IoU)} = \frac{TP}{TP + FP + FN}, \quad \text{POD} = \frac{TP}{TP + FN}, \quad \text{FAR} = \frac{FP}{TP + FP}, \quad \text{RMSE} = \sqrt{\frac{1}{N_{\text{union}}}\sum (h_{\text{sim}} - h_{\text{truth}})^2}
$$

参考图层来自不同浸水想定情景，生成过程见 [数据处理说明](../public/DATA_SOURCES.md)。比较两次计算时，请固定雨型、模拟时长和淹没阈值。
