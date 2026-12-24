# Shibuya-4D 地理数据来源与使用条件

本页说明 [data/shibuya/](data/shibuya/) 内的离线数据。项目的 MIT 许可适用于原创软件和配套文档。地理数据按以下各项来源和许可提供。发布修改版时，请保留相关署名、许可链接和加工说明，并注明自己的改动。

[manifest.json](data/shibuya/manifest.json) 记录了这份数据的范围、分辨率和来源。下列裁切、投影、插值、格式转换和模拟参数设置均由 Shibuya-4D 项目完成。原数据发布机构未对仿真结果作出认证。

## 日本国土交通省 Project PLATEAU

出典：国土交通省 [Project PLATEAU](https://www.mlit.go.jp/plateau/open-data/) 3D 都市モデル（東京都渋谷区、地域コード 13113）を加工して作成。

本项目按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用相关 3D 城市模型。原始权利归相应地方公共团体等权利人。参见 [PLATEAU 利用条件](https://www.mlit.go.jp/plateau/site-policy/) 和 [开放数据说明](https://www.mlit.go.jp/plateau/faq/)。

- `buildings.bin`、`bldg_meta.json` 和 `bldg_mask.rg32f` 来自涩谷区 LoD2 建筑瓦片。项目在场景范围内裁切网格，转换坐标，结合地面高程生成建筑掩膜，并补充部分地标名称。
- `hazard_truth.f32` 取自 2025 年版城南地区与涩谷川等流域的浸水想定图层。项目将水面高度与 GSI 地形高程相减，按原数据的水深等级约束取值，并在场景重叠处保留较大值。它表示多个情景合成的参考深度，不能作为某场降雨的实测记录。
- 源瓦片地址见仓库的 `scripts/02_fetch_plateau_bldg.py` 和 `scripts/05_fetch_hazard_truth.py`。前者查询最新目录，重新下载的版本可能与此数据快照不同。

## 日本国土地理院 GSI

出典：国土地理院 [地理院タイル](https://maps.gsi.go.jp/development/ichiran.html)（標高タイル、全国最新写真（シームレス））を加工して作成。

适用 [国土地理院内容使用条款](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html) 及瓦片目录中各图层的说明。

- `dem.f32` 由 `dem5a_png` 高程瓦片投影、裁切并重采样到 1 米网格。下载脚本在缺片时依次尝试 `dem5b_png` 和 `dem_png`。输出间距与原始测量精度是两个概念。
- `ortho.webp` 由 `seamlessphoto` 第 17 级影像拼接、重投影、裁切并编码为 4096 × 4096 的 WebP。
- 建筑基底、设施点高程和参考浸水深度也使用了这份地形数据。

## OpenStreetMap

© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。通过 Overpass API 提取的道路、公园、水系和设施数据，以及本项目据此制作的衍生数据库，按 [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/)（ODbL）提供。

- [surface_params.rgba8](data/shibuya/surface_params.rgba8) 将地类栅格化。糙率、入渗率与排水能力是项目设定的模拟参数。
- [pois.json](data/shibuya/pois.json) 合并了项目选定的地标及 OSM 点位，经范围筛选、去重和坐标转换后，附加了 GSI 地面高程。

以上两个文件可直接下载，处理方法见仓库的 `scripts/03_fetch_osm_surface.py` 和 `scripts/common_geo.py`。公开使用衍生数据库或基于它生成的作品时，请保留署名，并按 ODbL 第 4 节履行相同方式共享和提供机器可读数据或变更方法等适用义务。
