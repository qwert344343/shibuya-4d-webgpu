/**
 * Shibuya-4D WebGPU — Bottom Real-Time Geospatial Status Bar
 * Displays Ray-DEM picked WGS84 Lat/Lon, Local ENU (X/Z), DEM elevation, grid cell,
 * surface landuse, hovered building metadata, and open-data attribution.
 */

import { useState } from 'react';
import { Building2, Crosshair, Globe2, Info, Mountain, ShieldCheck, X } from 'lucide-react';
import { LanduseCode, type BuildingMeta, type TerrainPickResult } from '../types/sim';

export interface CursorGeoInfo {
  pick: TerrainPickResult;
  landuseCode: number;
  building: BuildingMeta | null;
  roofElev: number;
}

export interface BottomStatusBarProps {
  cursorInfo: CursorGeoInfo | null;
  triangleCount: number;
  vertexCount: number;
}

function getLanduseLabel(code: number): { text: string; colorClass: string } {
  switch (code) {
    case LanduseCode.Road:
      return { text: '道路干网', colorClass: 'text-sky-300' };
    case LanduseCode.Park:
      return { text: '绿地公园', colorClass: 'text-emerald-300' };
    case LanduseCode.River:
      return { text: '涩谷川水系', colorClass: 'text-cyan-300' };
    default:
      return { text: '城市硬化面', colorClass: 'text-slate-300' };
  }
}

export function BottomStatusBar({
  cursorInfo,
  triangleCount,
  vertexCount,
}: BottomStatusBarProps) {
  const [licenseOpen, setLicenseOpen] = useState(false);
  const lu = cursorInfo ? getLanduseLabel(cursorInfo.landuseCode) : null;

  return (
    <>
      <footer className="pointer-events-auto z-20 flex h-9 w-full shrink-0 items-center justify-between border-t border-cyan-500/20 bg-slate-950/90 px-4 font-mono text-[11px] text-slate-300 backdrop-blur-md">
      {/* Real-time Cursor Geospatial Readout */}
      <div className="flex min-w-0 items-center gap-3 overflow-hidden">
        {cursorInfo ? (
          <>
            <div className="flex items-center gap-1.5 whitespace-nowrap">
              <Globe2 className="h-3.5 w-3.5 text-cyan-400" />
              <span className="text-slate-500">WGS84</span>
              <span className="text-cyan-200">
                {cursorInfo.pick.lat.toFixed(6)}°N, {cursorInfo.pick.lon.toFixed(6)}°E
              </span>
            </div>

            <span className="text-slate-700">|</span>

            <div className="flex items-center gap-1.5 whitespace-nowrap">
              <Crosshair className="h-3.5 w-3.5 text-sky-400" />
              <span className="text-slate-500">ENU</span>
              <span>
                X:{' '}
                <span className="text-slate-100">
                  {cursorInfo.pick.x >= 0 ? '+' : ''}
                  {cursorInfo.pick.x.toFixed(1)}m
                </span>
              </span>
              <span>
                Z:{' '}
                <span className="text-slate-100">
                  {cursorInfo.pick.z >= 0 ? '+' : ''}
                  {cursorInfo.pick.z.toFixed(1)}m
                </span>
              </span>
            </div>

            <span className="text-slate-700">|</span>

            <div className="flex items-center gap-1.5 whitespace-nowrap">
              <Mountain className="h-3.5 w-3.5 text-emerald-400" />
              <span className="text-slate-500">DEM</span>
              <span className="font-semibold text-emerald-300">
                {cursorInfo.pick.y.toFixed(2)} m
              </span>
            </div>

            <span className="hidden text-slate-700 lg:inline">|</span>

            <div className="hidden items-center gap-1.5 whitespace-nowrap lg:flex">
              <span className="text-slate-500">CELL</span>
              <span className="text-slate-300">
                ({cursorInfo.pick.ix}, {cursorInfo.pick.iz})
              </span>
              {lu && <span className={`ml-1 ${lu.colorClass}`}>[{lu.text}]</span>}
            </div>

            {cursorInfo.building && (
              <>
                <span className="hidden text-slate-700 xl:inline">|</span>
                <div className="hidden min-w-0 items-center gap-1.5 truncate xl:flex">
                  <Building2 className="h-3.5 w-3.5 shrink-0 text-amber-300" />
                  <span className="truncate text-amber-200">{cursorInfo.building.name}</span>
                  <span className="shrink-0 text-slate-400">
                    (H {cursorInfo.building.height.toFixed(1)}m / 顶 {cursorInfo.roofElev.toFixed(1)}m)
                  </span>
                </div>
              </>
            )}
          </>
        ) : (
          <div className="flex items-center gap-2 text-slate-500">
            <Crosshair className="h-3.5 w-3.5 text-cyan-500/60" />
            <span>移动鼠标至三维涩谷地形查看实时 WGS84 经纬度、Local ENU 与 DEM 海拔高程</span>
          </div>
        )}
      </div>

      {/* Mesh Stats, Controls Hint & Open-Data License */}
      <div className="flex shrink-0 items-center gap-3 text-[10px] text-slate-500">
        {triangleCount > 0 && (
          <span className="hidden text-slate-400 2xl:inline">
            {(vertexCount / 1_000_000).toFixed(2)}M V / {(triangleCount / 1_000).toFixed(0)}k Tris
          </span>
        )}
        <span className="hidden lg:inline">左键旋转 · 右键平移 · 滚轮缩放</span>
        <span className="text-slate-700">|</span>
        <button
          type="button"
          onClick={() => setLicenseOpen(true)}
          title="查看开源地理数据版权声明与许可协议详情"
          className="flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-slate-400 transition hover:bg-slate-800/90 hover:text-cyan-200"
        >
          <Info className="h-3 w-3 text-cyan-400/80" />
          <span>PLATEAU · 国土地理院 · © OpenStreetMap contributors (ODbL)</span>
        </button>
      </div>
    </footer>

      {licenseOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="开源地理数据版权与许可声明"
          onClick={() => setLicenseOpen(false)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-2xl border border-cyan-500/35 bg-slate-900/96 p-5 text-xs text-slate-200 shadow-2xl shadow-black/80"
          >
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
                <h2 className="text-sm font-bold text-white">
                  Shibuya-4D 数据来源与许可
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setLicenseOpen(false)}
                aria-label="关闭版权声明"
                className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-3 flex flex-col gap-2.5 leading-relaxed">
              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-cyan-200">
                    1. Project PLATEAU 城市模型与浸水想定
                  </span>
                  <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                    CC BY 4.0
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  项目裁切并转换了日本国土交通省 Project PLATEAU 涩谷区 13113 的 LoD2 建筑模型。参考水深由 2025 年版多个浸水想定图层与地形数据合成。
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-cyan-200">
                    2. 国土地理院（GSI）高程与正射影像
                  </span>
                  <span className="rounded border border-sky-500/40 bg-sky-500/15 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                    GSI 使用条款
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  项目将国土地理院高程瓦片重采样到 1 米网格，并拼接、裁切和压缩全国最新写真（seamlessphoto）影像。
                </p>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-cyan-200">
                    3. OpenStreetMap 道路、绿地、水系与设施点
                  </span>
                  <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                    ODbL 1.0
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  © OpenStreetMap contributors。项目通过 Overpass API 提取地类和设施点，并补充地标、去重和生成地表参数。衍生数据库按 ODbL 1.0 提供。
                </p>
              </div>
            </div>

            <div className="mt-3 flex items-center justify-between border-t border-slate-800 pt-2.5 font-mono text-[10px] text-slate-400">
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-cyan-300">
                <a className="underline" href="./DATA_SOURCES.md" target="_blank" rel="noreferrer">
                  数据来源与许可链接
                </a>
                <a className="underline" href="./THIRD_PARTY_NOTICES.txt" target="_blank" rel="noreferrer">
                  软件许可与第三方声明
                </a>
              </div>
              <button
                type="button"
                onClick={() => setLicenseOpen(false)}
                className="cursor-pointer rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1 font-sans text-[11px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
              >
                关闭
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
