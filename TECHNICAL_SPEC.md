# Shibuya-4D WebGPU 技术说明

项目在浏览器中渲染东京涩谷站周边的三维场景，并在 GPU 上计算地表积水和不同高度的水平风场。前端直接读取 [离线数据](public/data/shibuya/)。安装、启动和交互操作见 [README](README.md)，已有测试结果见 [测试记录](docs/AUDIT_REPORT.md)。

## 1. 空间基准与数据来源

### 1.1 坐标与网格

场景中心位于涩谷站八公口附近，坐标为北纬 `35.658034°`、东经 `139.701636°`。覆盖范围为 `2048 m × 2048 m`。投影转换见 [common_geo.py](scripts/common_geo.py)。

- 经纬度先投影到 JGD2011 日本平面直角坐标系第 IX 系（`EPSG:6677`），再减去中心点偏移。场景中 X 向东，Y 向上，Z 向南，单位为米。
- 栅格从西北角开始，按行存储。列号 `ix` 沿 X 方向递增，行号 `iz` 沿 Z 方向递增。网格以 `cellSize = 2048 / gridSize` 计算间距。
- 随项目提供的地形与水场为 `2048 × 2048`，每格 1 米。离线脚本也支持 `1024 × 1024`，每格 2 米。风场使用固定的 `1024 × 1024` 网格。

```text
ix    = floor((x + 1024) / cellSize)
iz    = floor((z + 1024) / cellSize)
index = iz * gridSize + ix
```

有效下标范围为 `[0, gridSize)`。在边缘拾取或采样时，需先检查下标是否越界。

### 1.2 数据处理

| 数据 | 来源 | 处理脚本 | 产物 |
| --- | --- | --- | --- |
| 高程 | 日本国土地理院 GSI `dem5a_png`，缺失时尝试 `dem5b_png` 和 `dem_png` | [01_fetch_gsi_dem.py](scripts/01_fetch_gsi_dem.py) | `dem.f32` |
| 建筑 | Project PLATEAU 涩谷区 `13113` LoD2 3D Tiles | [02_fetch_plateau_bldg.py](scripts/02_fetch_plateau_bldg.py) | 网格、掩膜和建筑属性 |
| 地表与设施 | OpenStreetMap，经 Overpass 查询 | [03_fetch_osm_surface.py](scripts/03_fetch_osm_surface.py) | `surface_params.rgba8`、`pois.json` |
| 正射影像 | GSI `seamlessphoto` | [04_fetch_gsi_ortho.py](scripts/04_fetch_gsi_ortho.py) | `ortho.webp` |
| 参考浸水深度 | Project PLATEAU 浸水想定数据 | [05_fetch_hazard_truth.py](scripts/05_fetch_hazard_truth.py) | `hazard_truth.f32` |

各脚本把处理结果写入 `public/data/shibuya/`，并更新 `manifest.json`。原始下载缓存位于 `scripts/.cache/`，前端运行时不依赖该目录。数据来源和许可标注见 [地理数据来源与使用条件](public/DATA_SOURCES.md)。

重新生成数据后，先检查 `manifest.json` 的 `dataSource` 和 `sources.hazardTruth`。若浸水数据下载失败，脚本可能依据地形生成估算值。该图层仅用于离线测试，不能当作 PLATEAU 参考数据。开发用的 [模拟数据生成器](scripts/generate_dev_fallback.py) 也会写入同一数据目录。

## 2. 文件格式与 GPU 资源

### 2.1 离线文件

[DataLoader.ts](src/engine/DataLoader.ts) 相对于 Vite 的 `BASE_URL` 从 `data/shibuya/` 并行加载资源。生产构建使用相对路径，支持 GitHub Pages 的项目子目录。[sim.ts](src/types/sim.ts) 定义了字段类型、常量与缓冲区大小。下表按随项目提供的 `2048 × 2048` 网格列出布局。

| 文件 | 数据格式与含义 |
| --- | --- |
| `manifest.json` | 网格尺寸、场景范围、中心坐标、投影、高程范围、数据来源、建筑数量及可选图层标记 |
| `dem.f32` | 每格一个小端 `f32`，表示地面高程，单位为米，共 16 MiB |
| `bldg_mask.rg32f` | 每格两个交错的 `f32`，分别为屋顶高程和建筑编号，共 32 MiB |
| `surface_params.rgba8` | 每格四个无符号字节，依次为糙率、下渗率、排水能力和地类，共 16 MiB |
| `buildings.bin` | 16 字节文件头，后接顶点和三角形索引 |
| `bldg_meta.json` | 7,999 条建筑记录，含编号、名称、中心点、基底高程、高度、占地面积和用途 |
| `pois.json` | 26 个设施或地标的编号、名称、类别、平面坐标及高程 |
| `ortho.webp` | `4096 × 4096` 正射影像，每像素对应 0.5 米 |
| `hazard_truth.f32` | 每格一个小端 `f32`，表示参考浸水深度，单位为米，共 16 MiB |

将地表参数的 R、G、B 通道除以 255 后，分别线性映射到曼宁糙率 `0.01–0.10`、下渗率 `0–80 mm/h` 和排水能力 `0–150 mm/h`。A 通道直接保存地类编号，`0` 为不透水面，`1` 为道路，`2` 为公园，`3` 为河道。

**建筑二进制布局**

```text
header     4 × u32    magic (0x53484231), vertexCount, indexCount, reserved
vertex     8 × f32    x, y, z, nx, ny, nz, buildingId, relativeHeight
indices    u32[]      indexCount entries
```

每个顶点占 32 字节。文件总长度应为 `16 + 32 × vertexCount + 4 × indexCount` 字节。建筑编号用于连接网格、掩膜、属性表和受淹标记。

#### 在线加载

生产构建由 [packScene.ts](scripts/packScene.ts) 将五个二进制文件分别编码为带内容哈希的 `.pack` 文件，写入 `dist/data/shibuya/`。每个包使用 gzip，构建时调用[浏览器共用的解码器](src/engine/scenePack.ts) 还原并逐字节比对，任何差异都会中止构建。原文件仍可独立下载。

- 高程值按 32 位原始位模式做四轮水平和垂直差分，再进行 ZigZag 编码和字节分组。所有整数运算按 `2³²` 取模。
- 建筑网格按属性分组。每个顶点用首次引用它的三角形预测法线，按位异或保存预测值与原值的全部差异。位置、相对高度和索引使用差分编码。
- 建筑掩膜分开存储编号和屋顶高程，跳过零高程。参考浸水深度用变化标记和差分编码。地表参数直接用 gzip 压缩。正射影像和 JSON 沿用原文件。

浏览器在加载脚本和初始化 WebGPU 时预取地形与建筑包。`DecompressionStream` 负责解压，[Web Worker](src/engine/sceneDecoder.worker.ts) 还原数据并校验原文件的 SHA-256，随后将缓冲区转交主线程。若浏览器缺少所需能力、请求失败或校验不通过，加载器单独请求相应原文件。

如需复测，在浏览器开发者工具的网络面板禁用缓存，刷新并筛选 `data/shibuya/`。正常情况下应有 5 个压缩包、3 个 JSON 和 1 张 WebP，合计传输约 18.5 MiB（GitHub Pages）。仓库中的 9 个原文件合计约 121.8 MiB。

### 2.2 缓冲区与纹理

| 资源 | 布局 | 用途 |
| --- | --- | --- |
| `sweStateA`、`sweStateB` | 每格一个 `vec4<f32>`，每份 64 MiB | 交替读写水深、两个方向的流量及历史最大水深 |
| `editLayer` | 每格一个 `vec4<f32>`，64 MiB | 防洪墙高程增量、下渗增量、排水增量及建筑高度编辑值 |
| `baselineDepth` | 每格一个 `f32`，16 MiB | 保存改造前的水深快照 |
| `bldgFloodFlags` | 每个建筑编号一个 `u32`，长度为建筑数加一 | 建筑周边最大水深，单位为毫米 |
| `lbmDistA`、`lbmDistB` | 每格九个 `f32`，每份 36 MiB | D2Q9 风场分布函数双缓冲 |
| `windFieldTex` | `1024 × 1024` 的 `rgba16float`，8 MiB | 两个水平速度分量、速率和涡量，供切片和粒子采样 |
| `particleBuffer`、`trailBuffer` | 每粒子 32 字节状态及 6 个 16 字节轨迹点 | 计算平流并绘制连续丝带 |
| `statsOut` | `16 × u32`，64 字节 | 汇总积水、建筑影响和参考图层比对指标 |

`statsOut` 的前四个槽位按水深区间统计网格数。槽位 4 至 11 依次存放最大水深、积水体积、累计降雨量、累计下渗与排水量、受淹建筑数、最大流速、CFL 数和质量守恒误差。槽位 12 至 15 存放命中、误报、漏报和缩放后的水深误差平方和。单位和缩放因子见 `StatsOutIndex` 附近的字段说明。

## 3. 仿真与渲染

数值模型与比对指标见 [计算方法](docs/METHODS.md)。[SceneRenderer.ts](src/engine/SceneRenderer.ts) 负责调度计算与绘制。[WebGPUContext.ts](src/engine/WebGPUContext.ts) 管理设备、渲染目标和可选的 `timestamp-query` 计时。界面组件位于 [src/components/](src/components/)，着色器位于 [src/shaders/](src/shaders/)。

### 3.1 地表积水与空间编辑

`SWESolver` 通过 `swe_flux.wgsl` 计算相邻单元间的通量，再由 `swe_depth.wgsl` 根据通量散度、降雨、下渗和排水更新水深及峰值。`render_water.wgsl` 读取水场状态，可显示光学水面、水深或流速。

`CameraController` 将屏幕坐标对应的射线与地形求交。`WhatIfEditor` 根据交点更新 `editLayer`，支持防洪墙、建筑、透水区和泵站。比较不同方案时，先保存基线，在相同降雨条件下重跑改造方案，再对照积水量和受淹建筑数。`StatsReducer` 还会沿选定线段采样，供 `ProfileChart` 绘制高程、水深和流速。

### 3.2 风场与粒子

`LBMSolver` 根据建筑、地形、编辑层和当前切片高度更新障碍物掩膜。`lbm_step.wgsl` 使用 D2Q9 分布和 Smagorinsky LES 模型计算水平风场，将速度与涡量写入 `windFieldTex`。

`particle_advect.wgsl` 使用 RK2 中点法推进粒子并更新轨迹。水场模式从浅水求解器采样，风场和双场模式从风场纹理采样。`render_particles.wgsl` 读取轨迹，绘制随速度变色的丝带。

### 3.3 渲染与方案比对

渲染器先绘制级联阴影，再把地形、建筑、水面、风场切片和粒子合成到 HDR 目标。后处理阶段执行色调映射，并根据画质设置启用环境光遮蔽、泛光和多重采样。`GpuProfiler` 根据可用的适配器信息推荐画质档位。

- 卷帘 A 在左侧显示改造前快照，右侧显示当前方案。
- 卷帘 B 对比模拟最大水深和参考浸水图层。`TruthValidator` 在非建筑单元上统计 CSI、POD、FAR 和 RMSE。热力图中的绿色、红色和橙色分别表示命中、漏报和误报。
- `StoryDirector` 串联五段演示。用户可跳转到指定场景，按 `Esc` 或操作画布即可接管相机。

## 4. 本地验证

在安装好前端及 Python 依赖后，从项目根目录运行以下命令。

```bash
python -B scripts/verify_dataset.py --grid 2048 --ortho 4096
npm run typecheck
npm run build
```

数据检查包含文件长度、浮点值、索引范围和元数据。使用其他网格尺寸时，相应调整 `--grid` 与 `--ortho`。浏览器端的帧率和 GPU 耗时还会受到设备、分辨率和画质档位影响。
