# Shibuya-4D WebGPU

**[在线体验 Shibuya-4D →](https://qwert344343.github.io/shibuya-4d-webgpu/)** · 无需安装，建议使用开启硬件加速、支持 WebGPU 的桌面浏览器。

首次在线体验约需下载 **18.5 MiB** 的场景数据。浏览器无损还原完整网格和建筑模型，保留 4096 × 4096 正射影像。加载完成后，点击顶部 **演示剧本** 即可观看五幕演示，按 `Esc` 可随时切换到手动操作。

**在浏览器里模拟东京涩谷的暴雨积水与街区风场。** 沿道玄坂画一道防洪墙，重放同一场雨，再拖动卷帘，看看八公口附近的水深有没有变化，积水又流向了哪里。

[快速启动](#快速启动) · [动手试验](#动手试验) · [技术说明](TECHNICAL_SPEC.md) · [测试记录](docs/AUDIT_REPORT.md) · [数据来源](public/DATA_SOURCES.md) · [MIT 许可证](LICENSE)

| 场景 | 水场 | 风场 | 建筑与地标 |
| --- | --- | --- | --- |
| 涩谷站周边 2.048 km × 2.048 km | 2048 × 2048，每格 1 m | 1024 × 1024，每格 2 m | 7,999 栋 LoD2 建筑，26 处地标与设施 |

项目用 React 和 TypeScript 管理交互，用 WebGPU 和 WGSL 在本地计算、绘制水流与风场。仓库包含约 **122 MiB** 的地形、影像、建筑和参考浸水数据。安装前端依赖后可离线运行，无需 API 密钥、Python 或独立后端。

> [!IMPORTANT]
> 本项目用于可视化、教学和方案探索。参考浸水图合并了多个假设情景，不能用作实时预报、疏散指引或工程设计依据。

## 快速启动

准备 Node.js 和 npm，推荐 Node.js 22（22.13 及以上）或 24。使用支持 WebGPU 的桌面浏览器，开启硬件加速。下载并解压仓库源码，或克隆仓库后进入包含 `package.json` 的目录。

```bash
npm ci
npm run dev -- --host 127.0.0.1
```

打开终端显示的本地地址，默认是 [http://127.0.0.1:5173](http://127.0.0.1:5173)。完整演示约 2 分 40 秒，依次展示地形光照、暴雨、改造对比、风场和参考图层。返回终端按 `Ctrl+C` 停止服务。

<details>
<summary>Windows 快捷启动与生产预览</summary>

安装 Node.js 后，也可双击 `一键启动.bat`。脚本在缺少依赖时执行 `npm install`，随后使用 5173 端口并允许局域网访问。仅需本地访问时，建议使用上面的终端命令。

`一键停止.bat` 会终止监听 5173 端口的进程，使用前请确认该端口属于此项目。

要预览生产构建，请运行以下命令并打开终端显示的地址（默认端口 4173）。

```bash
npm run build
npm run preview -- --host 127.0.0.1
```

构建结果位于 `dist/`。脚本、样式和场景数据使用相对路径，可将整个目录的内容部署到 HTTPS 站点的根目录或子目录。请保留目录结构，直接双击 `index.html` 无法完成数据加载。

</details>

### GitHub Pages 部署

本仓库通过 [Pages 工作流](.github/workflows/pages.yml) 构建并发布 `dist/`。推送应用或数据到 `main` 后会自动更新。仅修改 README、技术说明或 `docs/` 下的文档时跳过部署。

`npm run build` 会自动生成并校验[无损压缩包](TECHNICAL_SPEC.md#在线加载)。开发服务器直接读取原文件。线上若浏览器不支持解压或某个文件校验失败，会改用对应的原文件，下载量会增加。

在自己的仓库中部署时，进入 **Settings → Pages**，将 **Source** 设为 **GitHub Actions**，然后在 **Actions → Deploy to GitHub Pages** 中选择 `main` 并运行工作流。

## 动手试验

### 一道防洪墙会改变哪条街的积水？

1. 在 **暴雨内涝** 模式选择 **百年一遇**，按 `2` 飞到道玄坂，按 `V` 切到水深视图。如仿真已暂停，按空格继续，直到街面出现明显积水。
2. 按空格暂停。在右侧 **Baseline A/B 减灾对比** 中点击 **冻结当前状态为 Baseline 基准**，记下基准时刻。
3. 选择 **防洪堤墙**，沿坡道拖动鼠标左键画墙。按 `Esc` 退出画笔，点击 **同雨型重跑对比**。
4. 到达相同的模拟时刻后暂停，打开 **A·改造对比**。左侧是基准快照，右侧是改造后的水场。拖动分割线，比较墙两侧的积水，再查看总积水量和受淹建筑数。

建议再试一次 **水文剖面**，横跨防洪墙拖出一条线。水深沿线的变化可以帮助判断积水是否转移到了其他街段。

### 改变风向和切片高度

按 `M` 切换到城市风场，按 `P` 开关流线粒子。在风向不变时升高切片，观察低矮建筑周围的尾流如何变化。按 `V` 在风速和涡量间切换。双场模式可在同一场景中同时观察风和水。

### 常用操作

| 操作 | 效果 |
| --- | --- |
| 左键拖动、右键拖动、滚轮 | 漫游时旋转、平移、缩放 |
| `1` / `2` / `3` / `4` | 涩谷全景、道玄坂、八公口、涩谷川 |
| `M` / `B` | 循环切换水场、风场、双场 / 切换地形底图与正射影像 |
| `V` / `P` | 切换当前场的显示方式 / 开关流线粒子 |
| `Space` / `R` | 暂停或继续 / 重置当前仿真 |
| `Ctrl+Z` 或 `⌘Z` / `Esc` | 撤销一次空间编辑 / 退出编辑工具或演示 |

## 工作原理

```mermaid
flowchart LR
    D["本地地形、建筑和地表参数"] --> W["浅水求解器 SWE"]
    D --> L["水平风场 LBM"]
    E["防洪墙、绿地、泵站"] --> W
    T["建筑编辑"] --> L
    W --> P["流线粒子与三维渲染"]
    L --> P
    W --> S["积水统计与方案对比"]
    H["参考浸水图层"] --> S
```

- **水场**使用局部惯性浅水方程。网格保存水深、双向流量和历史最大水深，降雨、入渗和排水共同影响积水量。
- **风场**使用 D2Q9 格子玻尔兹曼方法与 Smagorinsky 模型。切片高度决定哪些建筑构成障碍，结果描述该高度的水平流动。
- **图层比对**用模拟最大水深与 PLATEAU 衍生参考图层计算 CSI、POD、FAR 和 RMSE。卷帘 B 展示两者的空间差异。由于参考图层包含不同场景，这些指标不能单独说明某场雨的预测精度。

详见 [算法与公式](docs/METHODS.md)、[数据格式与显存布局](TECHNICAL_SPEC.md) 和 [压力测试记录](docs/AUDIT_REPORT.md)。

## 开发与数据校验

| 位置 | 用途 |
| --- | --- |
| [src/engine/](src/engine/) | 相机、仿真调度、GPU 资源与统计 |
| [src/shaders/](src/shaders/) | WGSL 计算和渲染着色器 |
| [src/components/](src/components/) | React 控制面板、卷帘和剖面图 |
| [public/data/shibuya/](public/data/shibuya/) | 可直接运行的离线数据与 [清单](public/data/shibuya/manifest.json) |
| [scripts/](scripts/) | Python 数据提取、转换与校验，以及生产构建时的[场景压缩](scripts/packScene.ts) |

前端改动可用 `npm run typecheck` 和 `npm run build` 检查。只有校验或重建数据才需要 Python。

<details>
<summary>校验随仓库提供的 9 个文件</summary>

使用 Python 3.10 或更高版本，在虚拟环境中安装校验器所需的依赖。

```bash
python -m pip install "numpy>=1.26" "pillow>=10" "pyproj>=3.6"
python -B scripts/verify_dataset.py --grid 2048 --ortho 4096
```

当前快照预期输出 `45 PASSED, 0 FAILED`。检查覆盖文件长度、数值范围、网格尺寸、建筑索引及元数据，不评估物理模型的准确性。

</details>

<details>
<summary>重新获取并处理地理数据</summary>

下列命令访问上游数据服务，并会覆盖 `public/data/shibuya/` 下的现有文件。建议在独立工作副本中执行。

```bash
python -m pip install -r scripts/requirements.txt
python scripts/01_fetch_gsi_dem.py --grid 2048
python scripts/02_fetch_plateau_bldg.py --grid 2048
python scripts/03_fetch_osm_surface.py --grid 2048
python scripts/04_fetch_gsi_ortho.py --grid 2048
python scripts/05_fetch_hazard_truth.py --grid 2048
python -B scripts/verify_dataset.py --grid 2048 --ortho 4096
```

上游版本和本地下载缓存会影响结果。检查 `manifest.json` 中的 `dataSource` 与 `sources`，尤其是 `sources.hazardTruth`。如遇网络错误，部分脚本会改用备用几何或地形估算值，不能将这些结果标作原始官方数据。

</details>

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 无法创建 WebGPU 设备 | 确认使用本地回环地址或 HTTPS，开启浏览器硬件加速，检查显卡驱动和浏览器的 WebGPU 支持。 |
| 加载停在数据阶段 | 线上可检查[演示站数据清单](https://qwert344343.github.io/shibuya-4d-webgpu/data/shibuya/manifest.json)是否可访问。本地请确认 `public/data/shibuya/` 文件齐全，并运行数据校验。 |
| 帧率低或显存紧张 | 切到 `Balanced` 或 `Eco` 档，减少粒子数量，先分别运行水场和风场。 |
| 端口被占用 | 使用 `npm run dev -- --host 127.0.0.1 --port 5174`，打开终端返回的地址。 |

## 许可与署名

原创代码、着色器、处理脚本及配套文档采用 [MIT 许可证](LICENSE)。前端依赖的版权与许可见 [第三方软件声明](public/THIRD_PARTY_NOTICES.txt)。

地理数据保留各自的使用条件。下游项目分发数据或构建产物时，请一并保留 [数据来源、加工方式及许可说明](public/DATA_SOURCES.md)。

| 数据 | 来源及条款 |
| --- | --- |
| 建筑和参考浸水图层 | 日本国土交通省 [Project PLATEAU](https://www.mlit.go.jp/plateau/open-data/)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| 高程与正射影像 | 日本国土地理院 [地理院タイル](https://maps.gsi.go.jp/development/ichiran.html)，[GSI 内容使用条款](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html) |
| 道路、绿地、水系及部分设施点 | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)，[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
