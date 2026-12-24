# Shibuya-4D WebGPU 测试记录

本页保存项目已有的数据校验、缺陷修复和运行测试结果。性能数据来自特定测试环境，供同一组场景间比较。文件格式和显存布局见 [技术说明](../TECHNICAL_SPEC.md)。

## 数据与功能检查

| 检查项 | 核查对象 | 实测结果 | 状态 |
| :--- | :--- | :--- | :---: |
| 官方真值 ETL 脚本 | `scripts/05_fetch_hazard_truth.py` | 12 线程并发解码 PLATEAU `13113` 3 套浸水想定 3D Tiles，内置无网洼地兜底 | **PASS** |
| 官方真值二进制包 | `public/data/shibuya/hazard_truth.f32` | 精确 `16,777,216 B` (`16.00 MB`, `2048²`)，0 NaN/Inf，湿覆 `64.57%`，最大水深 `7.18 m` | **PASS** |
| 数据集校验 | `scripts/verify_dataset.py` | **45 PASSED, 0 FAILED**（总离线包 `121.80 MB`，`2048²` / `4096²` / `7,999` 栋 LoD2） | **PASS** |
| GPU 真值归约引擎 | `src/engine/TruthValidator.ts` + `truth_compare.wgsl` | `2048²` 树状归约直写第 2.2 节 `statsOut[12..15]` + 32B 双缓冲异步回读 | **PASS** |
| 卷帘与误差热力图 | `render_water/terrain/whatif.wgsl` + `SplitCurtainOverlay.tsx` | 卷帘模式 A（Baseline vs What-If）与模式 B（SWE vs 真值）同步裁剪 3D 物体，误差热力图正常 | **PASS** |
| 遥测与演示剧本 | `GpuTelemetryPanel.tsx` + `StoryDirector.ts` + `StoryModeOverlay.tsx` | 使用 7 对 `timestamp-query` 槽位 `Q[0..13]`，5 幕 160s 剧本与跳幕/中断完整 | **PASS** |
| 编译构建基线 | `npx tsc --noEmit` & `npm run build` | 0 TypeScript 错误，0 Vite 构建错误 | **PASS** |

---

## 1. 数据与代码一致性

### 1.1 二进制格式与缓冲区布局
- **空间与二进制契约（第 1.1 / 2.1 节）**：`manifest.json`（`gridSize: 2048`, `worldSize: 2048`, `cellSize: 1.0`, `originLatLon: [35.658034, 139.701636]`, `epsg: "EPSG:6677"`, `dataSource: "real"`, `buildingCount: 7999`, `hasOrtho: true`, `orthoSize: 4096`, `hasHazardTruth: true`）与磁盘 9 个文件字节数 100% 匹配；`buildings.bin` Magic `0x53484231`、16B Header + `1,003,373 × 32B` 顶点 + `1,766,739 × 4B` 索引（`588,913` 三角面）严格对齐。
- **GPU Storage / Uniform 布局（第 2.2 节）**：
  - `sweStateA/B`：`64 MB × 2` (`2048² × vec4<f32>`)；`sweStatic`：`64 MB`；`editLayer`：`64 MB`（SWE / WhatIf / LBM 零拷贝共享）；`baselineDepth`：`16 MB`；`hazardTruth`：`16 MB`；
  - `lbmDistA/B`：`36 MB × 2` (`1024² × 9 × f32` SoA)；`windFieldTex`：`8 MB` (`1024² rgba16float`)；`solidMask`：`4 MB`；
  - `particleBuffer` + `trailBuffer`：`100k` = `12.8 MB` / `500k` = `64.0 MB` / `1,000k` = `128.0 MB`；
  - `bldgFloodFlags` / `bldgDemolished`：`8,000 × u32`；`statsOut`：固定为 `64 B (16 × u32)`，其中 `statsOut[12..15]` 由 `truth_compare.wgsl` 实时直写 `tp / fp / fn / sqErr_sum`；
  - 全链路 `gridSize` 参数化审计通过：仅 LBM 固定 `1024²`（固定风场分辨率）与地形/水面网格常量 `MESH_CELLS = 1024u`，其余所有物理/统计/编辑/真值 WGSL 与 TS 模块 100% 零 `1024` 硬编码。
- **静态扫描**：`src/` 下 **0 条调试 `console.log`**、**0 条 `TODO/FIXME`**、**0 条外网 HTTP/HTTPS 资源链接**。

### 1.2 缺陷与修复记录

| 编号 | 级别 | 发现位置 | 问题描述 | 修复方案与复测结果 |
| :---: | :---: | :--- | :--- | :--- |
| **BUG-01** | **P1** | `index.html` | 生产预览首次加载时浏览器自动请求 `/favicon.ico` 返回 `404 Not Found`，产生 1 条控制台报错 | 嵌入轻量内联 SVG `data:image/svg+xml` Favicon；复测 `15/15 HTTP 200`，**0 Console Error** |
| **BUG-02** | **P1** | `GpuTelemetryPanel.tsx` + `App.tsx` | Story Mode 第 5 幕（`1600×900`）同时开启 `GpuTelemetryPanel` 与 `StoryModeOverlay` 时底部角落重叠 `6.5 px` | 新增 `avoidBottomOverlap` 动态抬升至 `bottom-[200px]`；复测两者净间距 **`+13.5 px`**，完全无遮挡 |
| **BUG-03** | **P1** | `render_buildings.wgsl` + `SceneRenderer.ts` | 从重度洪涝切换至纯 `城市风场 LBM` 模式后，建筑仍残留历史 `bldgFloodFlags` 橙红脉冲高亮影响风场丝带对比度 | 复用 `scene.shadowParams.w` 传递 `sweActiveFlag`，纯 LBM 模式下关闭洪涝脉冲、切回 SWE/双场即时恢复；复测视觉对比度极佳 |
| **BUG-04** | **P1** | `render_buildings/wind_slice/particles.wgsl` | `struct SceneUniforms` 仍为 384B，缺少尾部 `curtainParams: vec4<f32>`（主缓冲区为 400B） | 全部 6 支场景渲染 WGSL 统一补齐 `curtainParams: vec4<f32>`，实现 400B 全局结构体逐字节一致 |
| **BUG-05** | **P1** | `SimControlPanel.tsx` + `SWESolver.ts` | 后端 SWE 已支持 `300 mm/h`，但前端自定义降雨滑块及过程线纵轴上限仍锁定在 `250 mm/h` | 滑块上限升至 `300 mm/h`（快捷档 `0/80/150/250/300`），过程线纵轴升至 `300`，满足极限压测直达需求 |
| **BUG-06** | **P1** | `BottomStatusBar.tsx` | 页脚开源声明仅写 `PLATEAU (CC BY 4.0) · GSI · OSM`，未标注 `Project PLATEAU` 完整名称与 `OSM (ODbL)` | 升级为 `Project PLATEAU (CC BY 4.0) · GSI · OSM (ODbL)` 并新增可点击《开源地理数据版权与合规声明》弹窗 |
| **BUG-07** | **P2** | `WhatIfEditor.ts` + `SceneRenderer.ts` | `getTotalVramBytes()` 未计入 What-If 动态网格 VB/IB 与 Uniform 字节数 | 新增 `WhatIfEditor.getVramBytes()` 并纳入总显存统计，实现 100% 精确显存监控 |
| **BUG-08** | **P2** | `vite.config.ts` | 生产构建单 JS 包 `691 kB` 触发 Rollup 500 kB 体积告警 | 配置 `manualChunks` 拆分 `vendor-react`/`vendor-icons`/`vendor-math`，主包降至 `444 kB`（gzip `116 kB`），**0 构建告警** |

### 1.3 GPU 资源生命周期测试

在运行态对 `SceneRenderer` 连续执行：
- 窗口缩放 4 次（`1600×900 → 1280×720 → 1920×1080 → 1366×768 → 1600×900`）
- 画质档位切换 `Ultra ↔ Balanced` × 4 轮
- 三物理模式切换 `SWE → LBM → Coupled → SWE` × 3 轮
- 粒子规模切换 `100k → 1M → 500k` 完整循环
- 重置模拟 `resetSwe()` + `resetLbm()` × 3 轮

| 检查节点 | 实测总显存 (Bytes) | 相对基线差值 | 结论 |
| :--- | :---: | :---: | :---: |
| 初始基线（`1600×900`, 500k 粒子） | `791,382,688 B` (`754.72 MB`) | `0 B` | — |
| 4 次窗口 Resize 复位后 | `791,382,688 B` | **`0 B`** | **PASS** |
| 4 轮 `Ultra ↔ Balanced` 切换后 | `791,382,688 B` | **`0 B`** | **PASS** |
| 3 轮三物理模式循环切换后 | `791,382,688 B` | **`0 B`** | **PASS** |
| 切换至 `100k` 粒子档位 | `740,182,688 B` (`705.89 MB`) | `-48.83 MB`（精确释放 `400k × 128B`） | **PASS** |
| 切换至 `1,000k` 极限粒子档位 | `855,382,688 B` (`815.76 MB`) | `+61.04 MB`（精确扩容 `500k × 128B`） | **PASS** |
| 切回 `500k` + 3 轮 Reset 最终态 | `791,382,688 B` (`754.72 MB`) | **`0 B`** | **PASS** |

---

## 2. 物理引擎压力测试

### 2.1 SWE 极限边界压测（`2048²` Ultra）
- **工况配置**：自定义恒定降雨 **`300 mm/h`** + `20×` 倍速 + `12` Sub-steps/帧 + 叠加 **5 道高防洪墙**（`3.5m–5.0m`）+ **3 栋 `250m` 新建摩天楼**，连续推进 `4,584` 个子步（物理时间 `423.4 s`）并同步实时渲染。
- **GPU 回读全网格体检（`SWESolver.inspectHealthAsync()` + `StatsReducer`）**：
  - `nanCount`：**`0`**（4,194,304 单元全量有限）
  - 湿单元数：`850,433`（深淹 `≥0.5m`：`7,655` 单元；总淹没面积 `37.35 ha`）
  - 最大水深：`3.861 m` | 最大流速：`4.052 m/s` | 受淹建筑：`6,342 栋` | 总积水方量：`70,380.34 m³`
  - CFL 数：`0.954`（通量防抽干与流速限制器稳定锁止）
  - **质量守恒相对误差**：**`0.0003%`**（含新建 3 栋 250m 塔楼排开水体精确记账，远优于 `< 0.1%` 指标）
  - Compute 耗时：`14.74 ms`（12 substeps 极限档），HDR Render：`2.02 ms`，显存：`754.74 MB`，**0 WebGPU Validation Error**。

### 2.2 LBM + 100 万粒子极限边界压测（`1024²` + `1,000,000` 粒子）
- **工况配置**：强台风 **`40 m/s`** + 6 Sub-steps/帧 + 快速 360° 风向急转（`0°→45°→90°→135°→180°→225°→270°→315°→360°→235°`）+ 同步剧烈拉动高度切片 `2m ↔ 200m`（`2→200→10→180→2→120→200→15→2→12m`）+ **`1,000,000` 条 6 节点丝带粒子**并发，累计迭代 `4,530` 步。
- **GPU 回读全网格与粒子体检（`LBMSolver.inspectHealthAsync()` + `ParticleSystem.inspectHealthAsync(65536)`）**：
  - LBM `nanCount`：**`0`**（1,048,576 单元全量有限）；Smagorinsky LES 有效松弛时间稳定锁止无发散；
  - 粒子 `nanCount`：**`0`**；活跃率 `99.93%`（`65,487 / 65,536` 抽样），平均丝带长度 `14.10 m`（最大 `31.89 m`）；
  - 最大狭管风速：`99.94 m/s`（Venturi 加速比 `2.50×`，受 Mach 物理防火墙保护），活跃涡旋单元：`334,577`；
  - 实测性能：**`129.9 FPS`**（`LBM 2.16 ms` + `1M Particle 1.88 ms` + `HDR Render 3.21 ms`），峰值显存 **`815.8 MB`**。

### 2.3 水场与风场并发测试（`1600×900`）
工况：`2048²` SWE（百年暴雨运行）+ `1024²` LBM（`24 m/s`）+ `500k` HDR 丝带粒子 + `2048²×2` CSM 软阴影 + GTAO + Bloom + ACES + **3D 左右卷帘分屏（模式 B）** 全部并发：

| 渲染模式 | 实测 FPS | SWE (ms) | LBM (ms) | 粒子 (ms) | CSM (ms) | HDR Render (ms) | Post (ms) | GPU 合计 (ms) | 峰值显存 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ultra 4×MSAA（全特效满载）** | **78.1** | 7.60 | 1.02 | 0.87 | 0.25 | 2.68 | 0.02 | **12.44 ms** | **754.7** |
| **Balanced 1×（轻量兼容）** | **83.6** | 7.66 | 0.95 | 0.80 | 0.25 | 2.02 | 0.02 | **11.70 ms** | **754.7** |
| **LBM + 500k 丝带 + 切片（Ultra）** | **150.3** | 0.00 | 2.03 | 0.85 | 0.31 | 2.94 | 0.03 | **6.16 ms** | **754.7** |
| **SWE 8 substeps + 卷帘 + 遥测（Ultra）** | **75.0** | 10.32 | 0.00 | 0.00 | 0.25 | 2.54 | 0.02 | **13.13 ms** | **754.7** |

> 在 Ultra 档下，双场并发场景记录到的 GPU 总耗时为 `12.44 ms`，帧率为 `78.1 FPS`。

### 2.4 场景性能汇总

以下数据来自既有测试，使用生产构建在 `1600×900` 分辨率下离线运行。不同显卡、浏览器和画质设置下的帧率会有差异。

| 测试场景 | 画质档位 | 实测帧率 (FPS) | SWE (ms) | LBM (ms) | 粒子 (ms) | CSM 阴影 (ms) | HDR 主渲染 (ms) | Post (ms) | 显存占用 (MB) | 稳定性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K 正射底座 + 24h CSM 软阴影** | Ultra 4×MSAA | **165.0** | 0.00 | 0.00 | 0.00 | 0.25 | 1.90 | 0.02 | 754.7 | 0 Error |
| **SWE `2048²` (8 substeps) + 卷帘 B + 遥测** | Ultra 4×MSAA | **75.0** | 10.32 | 0.00 | 0.00 | 0.25 | 2.54 | 0.02 | 754.7 | 0.0013% 误差 |
| **LBM `1024²` + 50 万丝带 + 风场切片** | Ultra 4×MSAA | **150.3** | 0.00 | 2.03 | 0.85 | 0.31 | 2.94 | 0.03 | 754.7 | 0 NaN |
| **LBM `1024²` 极限 `40 m/s` + 100 万丝带** | Ultra 4×MSAA | **129.9** | 0.00 | 2.16 | 1.88 | 0.30 | 3.21 | 0.03 | 815.8 | 0 NaN |
| **全满载双场耦合（SWE `2048²` + LBM `1024²` + 50万丝带 + CSM/GTAO/Bloom + 3D卷帘）** | **Ultra 4×MSAA** | **78.1** | **7.60** | **1.02** | **0.87** | **0.25** | **2.68** | **0.02** | **754.7** | **0 Error** |
| **全满载双场耦合（同上）** | Balanced 1× | **83.6** | 7.66 | 0.95 | 0.80 | 0.25 | 2.02 | 0.02 | 754.7 | 0 Error |
| **SWE 极限 `300 mm/h` + 5 道防洪墙 + 3 栋 250m 塔楼 + 12 substeps** | Ultra 4×MSAA | **56.0** | 14.74 | 0.00 | 0.00 | 0.28 | 2.02 | 0.02 | 754.7 | **0 NaN · 0.0003% 误差** |

> 离线冷启动测试中，加载地理数据用时 `706–845 ms`，上传至 GPU 并生成多级纹理用时 `71.8–73.3 ms`，首屏就绪用时约 `1.91 秒`。

---

## 3. 离线启动与演示模式

### 3.1 严格断网离线冷启动演练（`npm run build && npm run preview`）
通过 CDP `Fetch.enable` 拦截器在浏览器网络层**硬性阻断一切非 `127.0.0.1:4173` 外网请求**，并禁用浏览器缓存（`Network.setCacheDisabled(true)`）：
- **首屏冷启动墙钟耗时**：**`1,906.3 ms`**（`< 2,000 ms` 达标；其中 9 项离线资产并行读取 `706.4 ms` + GPU 零拷贝上传与 13 级 Mipmap 生成 `71.8 ms`）；
- **网络请求审计**：共 `15` 个本地请求，**`15/15 HTTP 200`**、**`0` 个外部请求**、**`0` 个失败/404 请求**；
- **全离线资产加载**：`dem.f32` (`2048²`)、`bldg_mask.rg32f`、`surface_params.rgba8`、`buildings.bin` (`7,999` 栋)、`bldg_meta.json`、`pois.json` (`26` POI)、`ortho.webp` (`4096²`)、`hazard_truth.f32` (`2048²`) **100% 离线就绪**。

### 3.2 五幕演示与交互测试
- **第 1 幕**：自动切换 4K GSI 正射影像并平滑扫掠东京 24h 太阳轨迹，CSM 软阴影与夜景窗格微光流畅演化（`165 FPS`）。
- **第 2 幕**：切入深空暗黑底图 + 百年一遇暴雨 `20×` 沿道玄坂陡坡冲刷汇流，水流丝带与建筑受淹脉冲同步激活。
- **第 3 幕**：自动冻结 Baseline 快照、部署 2 道防洪堤墙 + 1 条海绵绿带 + 2 座应急抽水泵站（共 5 项改造），自动拉动 **3D 卷帘 A** 左右扫描对比（实测减损：`积水方量 -32.5%` / `保护建筑 +24 栋`）。
- **第 4 幕**：零拷贝切换 `1024²` LBM + 50 万 HDR 发光丝带风场（`154 FPS`），高度切片平滑抬升并自动切入 **水风双场耦合**。
- **第 5 幕**：自动开启 **3D 卷帘 B（自研 SWE vs PLATEAU 官方真值）** + **空间一致度误差热力图** + **GPU Telemetry 面板**（22 分钟极端暴雨推进后实时输出 `CSI 9.0%` / `POD 9.3%` / `RMSE 0.80 m` / `质量误差 0.0013%`，且与 `statsOut[12..15]` 归约槽位 100% 一致；`GpuTelemetryPanel` 与 `StoryModeOverlay` 垂直间距 `13.5 px`，零遮挡）。
- **手动中断接管测试**：
  - 按 **`Esc`** 键：`story.isActive()` 瞬间置 `false`（**PASS**）；
  - 鼠标左键点击/拖拽 3D 画布：`story.isActive()` 瞬间置 `false` 并无缝交还相机操控权（**PASS**）。

---

## 4. 数据来源标注

- **页面版权声明核查**：底部状态栏常驻 **`Project PLATEAU (CC BY 4.0) · GSI · OSM (ODbL)`**，点击即可弹出完整《Shibuya-4D 开源地理数据版权与合规声明》模态框（自动化 DOM 与视觉截图双重验证 **PASS**）。
- 具体来源、离线规格与许可标注见 [数据来源与使用条件](../public/DATA_SOURCES.md)。
