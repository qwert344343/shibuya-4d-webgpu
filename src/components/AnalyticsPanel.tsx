/**
 * Shibuya-4D WebGPU — Real-Time GPU Flood Risk Analytics & Baseline A/B Panel
 * Driven by zero-stall 64-byte GPU tree reduction readbacks (every 10 frames):
 *   - 4-tier depth hazard area breakdown
 *   - Total volume, flooded building count (synced with 3D pulse), max depth/velocity, CFL & mass error
 *   - Baseline vs What-If A/B Snapshot Comparison (% deep flood reduction, volume drop, protected buildings)
 *   - 26 Shibuya Critical POI Real-Time Flood Alert List (click to fly camera)
 */

import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  BookmarkCheck,
  Building2,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Crosshair,
  FlaskConical,
  GitCompareArrows,
  Hospital,
  Layers,
  MapPin,
  RotateCcw,
  ShieldAlert,
  TrainFront,
  Trash2,
  Zap,
} from 'lucide-react';
import type {
  BaselineSnapshot,
  CurtainMode,
  CurtainState,
  PoiCategory,
  PoiFloodStatus,
  ShibuyaPoi,
  SimStats,
  TruthValidationMetrics,
  WhatIfSummary,
} from '../types/sim';

export interface AnalyticsPanelProps {
  stats: SimStats;
  pois: readonly PoiFloodStatus[];
  baseline: BaselineSnapshot | null;
  whatIfSummary: WhatIfSummary;
  truthMetrics: TruthValidationMetrics;
  truthHeatmapEnabled: boolean;
  curtain: CurtainState;
  onCaptureBaseline: () => void;
  onRerunAgainstBaseline: () => void;
  onClearBaseline: () => void;
  onToggleTruthHeatmap: () => void;
  onCurtainModeChange: (mode: CurtainMode) => void;
  onCurtainSplitXChange: (splitX: number) => void;
  onFlyToPoi: (poi: ShibuyaPoi) => void;
}

function formatArea(m2: number): string {
  if (m2 >= 100_000) return `${(m2 / 10_000).toFixed(2)} ha`;
  if (m2 >= 10_000) return `${(m2 / 10_000).toFixed(2)} ha`;
  return `${Math.round(m2).toLocaleString()} m²`;
}

function formatVolume(m3: number): string {
  if (m3 >= 100_000) return `${(m3 / 10_000).toFixed(2)} 万m³`;
  return `${Math.round(m3).toLocaleString()} m³`;
}

function formatClockShort(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

function getCategoryIcon(cat: PoiCategory) {
  switch (cat) {
    case 'station':
      return TrainFront;
    case 'hospital':
      return Hospital;
    case 'substation':
      return Zap;
    default:
      return MapPin;
  }
}

function getRiskBadge(level: PoiFloodStatus['riskLevel']): { label: string; cls: string } {
  switch (level) {
    case 4:
      return { label: '极危', cls: 'border-rose-500/60 bg-rose-500/25 text-rose-200' };
    case 3:
      return { label: '深淹', cls: 'border-orange-500/60 bg-orange-500/25 text-orange-200' };
    case 2:
      return { label: '预警', cls: 'border-amber-500/50 bg-amber-500/20 text-amber-200' };
    case 1:
      return { label: '浅积', cls: 'border-cyan-500/45 bg-cyan-500/15 text-cyan-200' };
    default:
      return { label: '安全', cls: 'border-slate-700 bg-slate-800/70 text-slate-400' };
  }
}

export function AnalyticsPanel({
  stats,
  pois,
  baseline,
  whatIfSummary,
  truthMetrics,
  truthHeatmapEnabled,
  curtain,
  onCaptureBaseline,
  onRerunAgainstBaseline,
  onClearBaseline,
  onToggleTruthHeatmap,
  onCurtainModeChange,
  onCurtainSplitXChange,
  onFlyToPoi,
}: AnalyticsPanelProps) {
  const [collapsed, setCollapsed] = useState(false);
  const [poiFilter, setPoiFilter] = useState<'all' | 'alert'>('all');

  const deepAreaM2 = stats.areaLv3M2 + stats.areaLv4M2;
  const alertedPoiCount = useMemo(
    () => pois.filter((p) => p.riskLevel >= 1).length,
    [pois],
  );
  const criticalPoiCount = useMemo(
    () => pois.filter((p) => p.riskLevel >= 3).length,
    [pois],
  );

  const sortedPois = useMemo(() => {
    const list = poiFilter === 'alert' ? pois.filter((p) => p.riskLevel >= 1) : [...pois];
    return list.sort((a, b) => b.depthM - a.depthM || b.maxDepthM - a.maxDepthM);
  }, [pois, poiFilter]);

  // Baseline vs What-If A/B Delta metrics
  const delta = useMemo(() => {
    if (!baseline) return null;
    const baseDeep = baseline.stats.areaLv3M2 + baseline.stats.areaLv4M2;
    const deepDiffPct =
      baseDeep > 1 ? ((deepAreaM2 - baseDeep) / baseDeep) * 100 : deepAreaM2 > 1 ? 100 : 0;
    const volDiffPct =
      baseline.stats.totalVolumeM3 > 1
        ? ((stats.totalVolumeM3 - baseline.stats.totalVolumeM3) / baseline.stats.totalVolumeM3) * 100
        : 0;
    const protectedBldgs = baseline.stats.floodedBuildingCount - stats.floodedBuildingCount;
    const depthDiffM = stats.maxDepthM - baseline.stats.maxDepthM;
    return { baseDeep, deepDiffPct, volDiffPct, protectedBldgs, depthDiffM };
  }, [baseline, deepAreaM2, stats]);

  if (collapsed) {
    return (
      <aside className="pointer-events-auto absolute top-3 right-3 z-20">
        <button
          type="button"
          onClick={() => setCollapsed(false)}
          title="展开受灾决策评估面板"
          className="flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-500/35 bg-slate-950/86 px-3 py-2 text-xs font-medium text-cyan-200 shadow-xl backdrop-blur-md transition hover:border-cyan-400/60"
        >
          <ChevronLeft className="h-3.5 w-3.5 text-slate-400" />
          <BarChart3 className="h-4 w-4 text-cyan-400" />
          <span className="font-mono text-amber-300">
            {stats.floodedBuildingCount.toLocaleString()} 栋
          </span>
          <span className="text-slate-600">·</span>
          <span className="font-mono text-sky-300">{formatVolume(stats.totalVolumeM3)}</span>
        </button>
      </aside>
    );
  }

  const totalArea = Math.max(stats.totalFloodAreaM2, 1);
  const p1 = (stats.areaLv1M2 / totalArea) * 100;
  const p2 = (stats.areaLv2M2 / totalArea) * 100;
  const p3 = (stats.areaLv3M2 / totalArea) * 100;
  const p4 = (stats.areaLv4M2 / totalArea) * 100;

  const massPass = stats.massErrorPercent < 0.1;

  return (
    <aside
      aria-label="GPU 实时受灾评估与决策分析面板"
      className="pointer-events-auto absolute top-3 right-3 z-20 flex max-h-[calc(100%-1.5rem)] w-[326px] flex-col overflow-hidden rounded-2xl border border-cyan-500/25 bg-slate-950/85 shadow-2xl shadow-black/60 backdrop-blur-md"
    >
      {/* Panel Header */}
      <div className="flex items-center justify-between border-b border-slate-800/90 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/35 bg-cyan-500/15">
            <BarChart3 className="h-4 w-4 text-cyan-300" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <h2 className="text-xs font-bold tracking-wide text-white">GPU 受灾决策评估</h2>
              <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1 py-0.2 font-mono text-[9px] text-cyan-300">
                64B 归约
              </span>
            </div>
            <p className="font-mono text-[10px] text-slate-400">
              {whatIfSummary.totalOps > 0
                ? `What-If 改造激活 (${whatIfSummary.totalOps} 项)`
                : '实时树状归约 · 建筑联动脉冲'}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setCollapsed(true)}
          title="收起评估面板"
          className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800 hover:text-white"
        >
          <ChevronRight className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex flex-col gap-3 overflow-y-auto p-3.5 text-xs">
        {/* Top 4 KPI Tiles */}
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-xl border border-amber-500/30 bg-slate-900/80 px-2.5 py-2">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>受淹建筑栋数</span>
              <Building2 className="h-3 w-3 text-amber-400" />
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-amber-300">
              {stats.floodedBuildingCount.toLocaleString()}
              <span className="ml-1 text-[10px] font-normal text-slate-400">栋</span>
            </div>
            <div className="font-mono text-[9px] text-slate-500">周边水深 ≥ 5 cm 实时脉冲</div>
          </div>

          <div className="rounded-xl border border-sky-500/30 bg-slate-900/80 px-2.5 py-2">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>总积水方量</span>
              <ShieldAlert className="h-3 w-3 text-sky-400" />
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-sky-300">
              {formatVolume(stats.totalVolumeM3)}
            </div>
            <div className="font-mono text-[9px] text-slate-500">
              深淹(≥0.5m) {formatArea(deepAreaM2)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 px-2.5 py-1.5">
            <div className="text-[10px] text-slate-400">最大水深 / 流速</div>
            <div className="mt-0.5 font-mono text-xs font-bold text-white">
              <span className="text-rose-300">{stats.maxDepthM.toFixed(2)}m</span>
              <span className="mx-1 text-slate-600">/</span>
              <span className="text-cyan-300">{stats.maxVelocityMs.toFixed(2)} m/s</span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 px-2.5 py-1.5">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>质量误差 / CFL</span>
              {massPass ? (
                <CheckCircle2 className="h-3 w-3 text-emerald-400" />
              ) : (
                <AlertTriangle className="h-3 w-3 text-amber-400" />
              )}
            </div>
            <div className="mt-0.5 font-mono text-xs font-bold">
              <span className={massPass ? 'text-emerald-300' : 'text-amber-300'}>
                {stats.massErrorPercent.toFixed(3)}%
              </span>
              <span className="mx-1 text-slate-600">/</span>
              <span className="text-slate-200">{stats.cfl.toFixed(2)}</span>
            </div>
          </div>
        </div>

        {/* 4-Tier Flooded Area Breakdown */}
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-2.5">
          <div className="mb-1.5 flex items-center justify-between text-[11px]">
            <span className="font-semibold text-slate-200">分级淹没面积</span>
            <span className="font-mono text-[10px] text-cyan-300">
              合计 {formatArea(stats.totalFloodAreaM2)}
            </span>
          </div>

          {/* Stacked proportional hazard bar */}
          <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
            {stats.totalFloodAreaM2 > 0 && (
              <>
                <div style={{ width: `${p1}%` }} className="bg-cyan-400 transition-all duration-200" />
                <div style={{ width: `${p2}%` }} className="bg-blue-500 transition-all duration-200" />
                <div style={{ width: `${p3}%` }} className="bg-orange-400 transition-all duration-200" />
                <div style={{ width: `${p4}%` }} className="bg-rose-500 transition-all duration-200" />
              </>
            )}
          </div>

          <div className="mt-2 grid grid-cols-2 gap-x-2 gap-y-1 font-mono text-[10px]">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-2 w-2 rounded-sm bg-cyan-400" />
                0.05–0.2m
              </span>
              <span className="text-slate-200">{formatArea(stats.areaLv1M2)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-2 w-2 rounded-sm bg-blue-500" />
                0.2–0.5m
              </span>
              <span className="text-slate-200">{formatArea(stats.areaLv2M2)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-2 w-2 rounded-sm bg-orange-400" />
                0.5–1.0m
              </span>
              <span className="text-orange-200">{formatArea(stats.areaLv3M2)}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-slate-400">
                <span className="h-2 w-2 rounded-sm bg-rose-500" />
                ≥ 1.0m 极危
              </span>
              <span className="text-rose-300">{formatArea(stats.areaLv4M2)}</span>
            </div>
          </div>
        </div>

        {/* Baseline vs What-If A/B Snapshot Comparison */}
        <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/25 p-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-indigo-200">
              <GitCompareArrows className="h-3.5 w-3.5 text-indigo-400" />
              <span>Baseline A/B 减灾对比</span>
            </span>
            {baseline && (
              <span className="font-mono text-[9px] text-indigo-300/80">
                基准 T={formatClockShort(baseline.capturedAtSimTimeSec)}
              </span>
            )}
          </div>

          {!baseline ? (
            <div className="mt-2 flex flex-col gap-1.5">
              <p className="text-[10px] leading-relaxed text-slate-400">
                先运行暴雨并点击下方按钮冻结“改造前”快照，再布设防洪墙/海绵/泵站重跑，即可量化输出减灾降幅。
              </p>
              <button
                type="button"
                onClick={onCaptureBaseline}
                className="flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-indigo-400/50 bg-indigo-500/20 px-2.5 py-1.5 text-[11px] font-semibold text-indigo-100 transition hover:bg-indigo-500/30"
              >
                <BookmarkCheck className="h-3.5 w-3.5" />
                <span>冻结当前状态为 Baseline 基准</span>
              </button>
            </div>
          ) : (
            <div className="mt-2 flex flex-col gap-2">
              {delta && (
                <div className="grid grid-cols-3 gap-1.5 text-center font-mono">
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-1.5">
                    <div className="text-[9px] text-slate-400">深积水面积</div>
                    <div
                      className={`mt-0.5 text-xs font-bold ${
                        delta.deepDiffPct <= 0 ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {delta.deepDiffPct > 0 ? '+' : ''}
                      {delta.deepDiffPct.toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-1.5">
                    <div className="text-[9px] text-slate-400">积水方量</div>
                    <div
                      className={`mt-0.5 text-xs font-bold ${
                        delta.volDiffPct <= 0 ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {delta.volDiffPct > 0 ? '+' : ''}
                      {delta.volDiffPct.toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-1.5">
                    <div className="text-[9px] text-slate-400">保护建筑</div>
                    <div
                      className={`mt-0.5 text-xs font-bold ${
                        delta.protectedBldgs >= 0 ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {delta.protectedBldgs >= 0 ? `+${delta.protectedBldgs}` : delta.protectedBldgs} 栋
                    </div>
                  </div>
                </div>
              )}

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={onRerunAgainstBaseline}
                  title="保留全部 What-If 改造与 Baseline，以同雨型从 00:00 重跑对比"
                  className="flex flex-1 cursor-pointer items-center justify-center gap-1 rounded-lg border border-emerald-400/45 bg-emerald-500/20 px-2 py-1 text-[10px] font-semibold text-emerald-100 transition hover:bg-emerald-500/30"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>同雨型重跑对比</span>
                </button>
                <button
                  type="button"
                  onClick={onCaptureBaseline}
                  title="重新覆盖 Baseline 快照"
                  className="cursor-pointer rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-2 py-1 text-[10px] font-medium text-indigo-200 transition hover:bg-indigo-500/25"
                >
                  更新
                </button>
                <button
                  type="button"
                  onClick={onClearBaseline}
                  title="清除 Baseline 基准"
                  className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-lg border border-slate-700 bg-slate-900 text-slate-400 transition hover:border-rose-500/50 hover:text-rose-300"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </div>
            </div>
          )}
        </div>

        {/* PLATEAU Official Truth Scientific Validation & 3D Split-Screen Curtain */}
        <div className="rounded-xl border border-violet-500/35 bg-violet-950/20 p-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-violet-200">
              <FlaskConical className="h-3.5 w-3.5 text-violet-400" />
              <span>PLATEAU 官方真值验证</span>
            </span>
            <span className="rounded border border-violet-400/35 bg-violet-500/15 px-1.5 py-0.2 font-mono text-[9px] text-violet-200">
              {truthMetrics.hasTruthData ? '13113 2048²' : '无真值层'}
            </span>
          </div>

          {truthMetrics.hasTruthData ? (
            <div className="mt-2 flex flex-col gap-2">
              {/* CSI / POD / RMSE KPI Grid */}
              <div className="grid grid-cols-3 gap-1.5 text-center font-mono">
                <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-1.5" title="Critical Success Index (IoU) = TP / (TP + FP + FN)">
                  <div className="text-[9px] text-slate-400">CSI (IoU)</div>
                  <div className="mt-0.5 text-xs font-bold text-emerald-300">
                    {(truthMetrics.csi * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-1.5" title="Probability of Detection (命中率) = TP / (TP + FN)">
                  <div className="text-[9px] text-slate-400">POD 命中</div>
                  <div className="mt-0.5 text-xs font-bold text-cyan-300">
                    {(truthMetrics.pod * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-950/75 p-1.5" title={`Root Mean Square Error | Bias: ${truthMetrics.biasM >= 0 ? '+' : ''}${truthMetrics.biasM.toFixed(2)}m`}>
                  <div className="text-[9px] text-slate-400">RMSE</div>
                  <div className="mt-0.5 text-xs font-bold text-amber-300">
                    {truthMetrics.rmseM.toFixed(2)}m
                  </div>
                </div>
              </div>

              {/* TP / FN / FP Spatial Agreement Proportional Bar */}
              {(() => {
                const u = Math.max(1, truthMetrics.tp + truthMetrics.fn + truthMetrics.fp);
                const tpPct = (truthMetrics.tp / u) * 100;
                const fnPct = (truthMetrics.fn / u) * 100;
                const fpPct = (truthMetrics.fp / u) * 100;
                return (
                  <div>
                    <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div style={{ width: `${tpPct}%` }} className="bg-emerald-400" title={`TP 吻合: ${truthMetrics.tp.toLocaleString()}`} />
                      <div style={{ width: `${fnPct}%` }} className="bg-rose-500" title={`FN 漏报: ${truthMetrics.fn.toLocaleString()}`} />
                      <div style={{ width: `${fpPct}%` }} className="bg-orange-400" title={`FP 过报: ${truthMetrics.fp.toLocaleString()}`} />
                    </div>
                    <div className="mt-1 flex items-center justify-between font-mono text-[9px]">
                      <span className="flex items-center gap-1 text-emerald-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                        吻合 {tpPct.toFixed(0)}%
                      </span>
                      <span className="flex items-center gap-1 text-rose-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-rose-500" />
                        漏报 {fnPct.toFixed(0)}%
                      </span>
                      <span className="flex items-center gap-1 text-orange-300">
                        <span className="h-1.5 w-1.5 rounded-full bg-orange-400" />
                        过报 {fpPct.toFixed(0)}%
                      </span>
                    </div>
                  </div>
                );
              })()}

              {/* Spatial Agreement Error Heatmap Toggle */}
              <button
                type="button"
                onClick={onToggleTruthHeatmap}
                className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-semibold transition ${
                  truthHeatmapEnabled
                    ? 'border-emerald-400/70 bg-emerald-500/25 text-emerald-100 shadow-[0_0_12px_rgba(16,185,129,0.25)]'
                    : 'border-violet-400/45 bg-violet-500/15 text-violet-100 hover:bg-violet-500/25'
                }`}
              >
                <Layers className="h-3.5 w-3.5" />
                <span>{truthHeatmapEnabled ? '关闭空间误差热力图' : '叠加空间一致度误差热力图'}</span>
              </button>

              {/* 3D Split-Screen Curtain Mode Switcher */}
              <div className="rounded-lg border border-slate-800/90 bg-slate-950/60 p-2">
                <div className="mb-1.5 flex items-center justify-between text-[10px]">
                  <span className="flex items-center gap-1 font-semibold text-cyan-200">
                    <Columns2 className="h-3 w-3 text-cyan-400" />
                    <span>3D 屏幕左右卷帘对比</span>
                  </span>
                  {curtain.mode !== 'off' && (
                    <span className="font-mono text-[9px] text-cyan-300">
                      splitX {Math.round(curtain.splitX * 100)}%
                    </span>
                  )}
                </div>
                <div className="grid grid-cols-3 gap-1 text-[10px]">
                  <button
                    type="button"
                    onClick={() => onCurtainModeChange('off')}
                    className={`cursor-pointer rounded-md border py-1 font-medium transition ${
                      curtain.mode === 'off'
                        ? 'border-slate-500 bg-slate-700/70 text-white'
                        : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    关闭
                  </button>
                  <button
                    type="button"
                    onClick={() => onCurtainModeChange('baseline_vs_whatif')}
                    title="模式 A：左 = 改造前 Baseline，右 = 改造后 What-If（若未冻结将自动捕捉当前快照）"
                    className={`cursor-pointer rounded-md border py-1 font-medium transition ${
                      curtain.mode === 'baseline_vs_whatif'
                        ? 'border-amber-400/65 bg-amber-500/25 text-amber-100'
                        : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-amber-200'
                    }`}
                  >
                    A·改造对比
                  </button>
                  <button
                    type="button"
                    onClick={() => onCurtainModeChange('swe_vs_truth')}
                    title="模式 B：左 = 自研 WebGPU SWE (2048²)，右 = PLATEAU 官方真值"
                    className={`cursor-pointer rounded-md border py-1 font-medium transition ${
                      curtain.mode === 'swe_vs_truth'
                        ? 'border-violet-400/65 bg-violet-500/25 text-violet-100'
                        : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:text-violet-200'
                    }`}
                  >
                    B·官方真值
                  </button>
                </div>
                {curtain.mode !== 'off' && (
                  <div className="mt-2 flex items-center gap-2">
                    <span className="font-mono text-[9px] text-slate-400">左</span>
                    <input
                      type="range"
                      aria-label="卷帘分割线位置"
                      min={0.05}
                      max={0.95}
                      step={0.01}
                      value={curtain.splitX}
                      onChange={(e) => onCurtainSplitXChange(Number(e.target.value))}
                      className="h-1.5 flex-1 cursor-pointer appearance-none rounded-full bg-slate-800 accent-cyan-400"
                    />
                    <span className="font-mono text-[9px] text-slate-400">右</span>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <p className="mt-1.5 text-[10px] text-slate-400">
              未检测到 hazard_truth.f32，请运行 scripts/05_fetch_hazard_truth.py 生成真值层。
            </p>
          )}
        </div>

        {/* 26 Shibuya Key POI Flood Alert List */}
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
              <span>重点 POI 淹没告警 ({pois.length})</span>
            </span>
            <div className="flex items-center gap-1 font-mono text-[10px]">
              <button
                type="button"
                onClick={() => setPoiFilter('all')}
                className={`cursor-pointer rounded px-1.5 py-0.5 transition ${
                  poiFilter === 'all'
                    ? 'bg-cyan-500/25 text-cyan-200'
                    : 'bg-slate-800/80 text-slate-400 hover:text-white'
                }`}
              >
                全部 {pois.length}
              </button>
              <button
                type="button"
                onClick={() => setPoiFilter('alert')}
                className={`cursor-pointer rounded px-1.5 py-0.5 transition ${
                  poiFilter === 'alert'
                    ? 'bg-amber-500/25 text-amber-200'
                    : 'bg-slate-800/80 text-slate-400 hover:text-white'
                }`}
              >
                告警 {alertedPoiCount}
                {criticalPoiCount > 0 ? ` (${criticalPoiCount}危)` : ''}
              </button>
            </div>
          </div>

          <div className="flex max-h-[210px] flex-col gap-1 overflow-y-auto pr-0.5">
            {sortedPois.length === 0 ? (
              <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 px-3 py-4 text-center text-[10px] text-slate-500">
                当前暂无达到 5 cm 告警阈值的重点设施
              </div>
            ) : (
              sortedPois.map((item) => {
                const Icon = getCategoryIcon(item.poi.category);
                const badge = getRiskBadge(item.riskLevel);
                return (
                  <button
                    key={item.poi.id}
                    type="button"
                    onClick={() => onFlyToPoi(item.poi)}
                    title={`点击飞往 ${item.poi.name} (海拔 ${item.poi.elev.toFixed(1)}m)`}
                    className="group flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-900/60 px-2 py-1.5 text-left transition hover:border-cyan-500/45 hover:bg-slate-800/80"
                  >
                    <div className="flex min-w-0 items-center gap-1.5">
                      <Icon className="h-3.5 w-3.5 shrink-0 text-slate-400 group-hover:text-cyan-300" />
                      <div className="min-w-0">
                        <div className="truncate text-[11px] font-medium text-slate-200 group-hover:text-white">
                          {item.poi.name}
                        </div>
                        <div className="font-mono text-[9px] text-slate-500">
                          EL {item.poi.elev.toFixed(1)}m · v={item.speedMs.toFixed(2)}m/s
                        </div>
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <span
                        className={`font-mono text-[11px] font-bold ${
                          item.riskLevel >= 3
                            ? 'text-rose-300'
                            : item.riskLevel >= 2
                              ? 'text-amber-300'
                              : item.riskLevel >= 1
                                ? 'text-cyan-300'
                                : 'text-slate-500'
                        }`}
                      >
                        {item.depthM.toFixed(2)}m
                      </span>
                      <span
                        className={`rounded border px-1 py-0.2 font-mono text-[9px] ${badge.cls}`}
                      >
                        {badge.label}
                      </span>
                      <Crosshair className="h-3 w-3 text-slate-600 opacity-0 transition group-hover:text-cyan-400 group-hover:opacity-100" />
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>
      </div>
    </aside>
  );
}
