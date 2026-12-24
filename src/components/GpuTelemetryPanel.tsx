/**
 * Shibuya-4D WebGPU — GPU Hardware Profiler, Auto-Tier & Timestamp Telemetry Panel
 *
 * Displays:
 *   - Automatic NVIDIA / AMD / Intel / Apple GPU recognition (vendor badge, model, arch, form factor)
 *   - Detected / Calibrated VRAM capacity with live VRAM utilization progress bar & quick calibration pills
 *   - Active vs Recommended quality tier (Eco / Balanced / Ultra / Extreme) with 1-click restore
 *   - All 6 WebGPU timestamp-query passes (slots 0..13) adapted to active tier settings
 *   - Scientific numerical stability (Mass Conservation Error %, CFL) & FPS history sparkline
 */

import { useEffect, useRef } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { getQualityPreset, QUALITY_PRESETS, QUALITY_TIER_ORDER } from '../engine/GpuProfiler';
import type { GPUAdapterSummary } from '../engine/WebGPUContext';
import type {
  GpuHardwareProfile,
  GpuVendor,
  PassTelemetry,
  PhysicsMode,
  RenderQualityTier,
  SimStats,
  VramDetectionSource,
} from '../types/sim';

export interface GpuTelemetryPanelProps {
  open: boolean;
  avoidBottomOverlap?: boolean;
  telemetry: PassTelemetry;
  stats: SimStats;
  physicsMode: PhysicsMode;
  qualityTier: RenderQualityTier;
  vramBytes: number;
  adapterSummary: GPUAdapterSummary | null;
  gpuProfile: GpuHardwareProfile | null;
  onQualityTierChange: (tier: RenderQualityTier) => void;
  onOverrideVramGb: (vramGb: number) => void;
  onClose: () => void;
}

interface PassRow {
  id: string;
  label: string;
  slots: string;
  ms: number;
  barClass: string;
  textClass: string;
}

const FRAME_BUDGET_MS = 16.67; // 60 FPS target budget
const VRAM_CALIBRATION_OPTIONS: readonly number[] = [4, 6, 8, 12, 16, 24];

function getVendorStyle(vendor: GpuVendor): {
  label: string;
  badgeClass: string;
  borderClass: string;
} {
  switch (vendor) {
    case 'nvidia':
      return {
        label: 'NVIDIA',
        badgeClass: 'border-lime-400/55 bg-lime-500/18 text-lime-300',
        borderClass: 'border-lime-500/30',
      };
    case 'amd':
      return {
        label: 'AMD',
        badgeClass: 'border-rose-400/55 bg-rose-500/18 text-rose-300',
        borderClass: 'border-rose-500/30',
      };
    case 'intel':
      return {
        label: 'INTEL',
        badgeClass: 'border-sky-400/55 bg-sky-500/18 text-sky-300',
        borderClass: 'border-sky-500/30',
      };
    case 'apple':
      return {
        label: 'APPLE',
        badgeClass: 'border-slate-300/45 bg-slate-400/15 text-slate-200',
        borderClass: 'border-slate-400/30',
      };
    case 'software':
      return {
        label: 'SOFTWARE',
        badgeClass: 'border-amber-400/55 bg-amber-500/18 text-amber-300',
        borderClass: 'border-amber-500/30',
      };
    default:
      return {
        label: 'WEBGPU',
        badgeClass: 'border-cyan-400/45 bg-cyan-500/15 text-cyan-200',
        borderClass: 'border-cyan-500/30',
      };
  }
}

function getFormFactorLabel(ff: GpuHardwareProfile['formFactor']): string {
  switch (ff) {
    case 'discrete':
      return '桌面独显';
    case 'laptop':
      return '移动独显';
    case 'integrated':
      return '集成核显';
    case 'software':
      return '软件光栅';
    default:
      return 'GPU 适配器';
  }
}

function getVramSourceLabel(src: VramDetectionSource): string {
  switch (src) {
    case 'parsed':
      return '驱动字符串解析';
    case 'database':
      return '型号库匹配';
    case 'user_override':
      return '手动校准';
    default:
      return '架构容量估算';
  }
}

export function GpuTelemetryPanel({
  open,
  avoidBottomOverlap = false,
  telemetry,
  stats,
  physicsMode,
  qualityTier,
  vramBytes,
  adapterSummary,
  gpuProfile,
  onQualityTierChange,
  onOverrideVramGb,
  onClose,
}: GpuTelemetryPanelProps) {
  const fpsHistoryRef = useRef<number[]>([]);

  useEffect(() => {
    if (telemetry.fps > 0) {
      const hist = fpsHistoryRef.current;
      hist.push(telemetry.fps);
      if (hist.length > 48) hist.shift();
    }
  }, [telemetry]);

  if (!open) return null;

  const preset = getQualityPreset(qualityTier);
  const shadowMs = telemetry.shadowMs ?? 0;
  const postMs = telemetry.postMs ?? 0;

  const csmLabel = preset.csmEnabled
    ? `CSM ${preset.csmSize}²×2 级联阴影`
    : 'CSM 阴影 (Eco 已关闭)';
  const renderLabel =
    preset.sampleCount === 4 ? 'HDR 4×MSAA 主场景渲染' : 'HDR 1× 主场景渲染';
  const postLabel = preset.enableGtao
    ? 'Post (GTAO+Bloom+ACES)'
    : preset.enableBloom
      ? 'Post (Bloom+ACES)'
      : 'Post (ACES 色调映射)';

  const rows: PassRow[] = [
    {
      id: 'swe',
      label: 'SWE 2048² 浅水计算',
      slots: 'Q[2..3]',
      ms: telemetry.sweComputeMs,
      barClass: 'bg-sky-400',
      textClass: 'text-sky-300',
    },
    {
      id: 'lbm',
      label: 'LBM 1024² 风场 LES',
      slots: 'Q[10..11]',
      ms: telemetry.lbmComputeMs,
      barClass: 'bg-teal-400',
      textClass: 'text-teal-300',
    },
    {
      id: 'particle',
      label: `丝带粒子 RK2 (${(preset.particleCount / 1000).toFixed(0)}k 档位)`,
      slots: 'Q[12..13]',
      ms: telemetry.particleComputeMs,
      barClass: 'bg-fuchsia-400',
      textClass: 'text-fuchsia-300',
    },
    {
      id: 'csm',
      label: csmLabel,
      slots: 'Q[4..7]',
      ms: shadowMs,
      barClass: 'bg-amber-400',
      textClass: 'text-amber-300',
    },
    {
      id: 'render',
      label: renderLabel,
      slots: 'Q[0..1]',
      ms: telemetry.renderMs,
      barClass: 'bg-cyan-400',
      textClass: 'text-cyan-300',
    },
    {
      id: 'post',
      label: postLabel,
      slots: 'Q[8..9]',
      ms: postMs,
      barClass: 'bg-violet-400',
      textClass: 'text-violet-300',
    },
  ];

  const totalGpuMs = rows.reduce((acc, r) => acc + r.ms, 0);
  const scaleMaxMs = Math.max(FRAME_BUDGET_MS, totalGpuMs * 1.15);
  const budgetPct = (FRAME_BUDGET_MS / scaleMaxMs) * 100;
  const vramMb = vramBytes / (1024 * 1024);
  const totalVramMb = (gpuProfile?.vramGb ?? 8) * 1024;
  const vramUsagePct = Math.min(100, (vramMb / Math.max(1024, totalVramMb)) * 100);
  const massOk = stats.massErrorPercent < 0.1;
  const cflOk = stats.cfl <= 0.85;

  const hist = fpsHistoryRef.current;
  const recentAvgFps =
    hist.length >= 10
      ? hist.slice(-10).reduce((a, b) => a + b, 0) / 10
      : telemetry.fps;
  const currentTierIdx = QUALITY_TIER_ORDER.indexOf(qualityTier);
  const lowerTier: RenderQualityTier | null =
    currentTierIdx > 0 ? QUALITY_TIER_ORDER[currentTierIdx - 1] : null;
  const showLowFpsSuggestion = hist.length >= 10 && recentAvgFps > 0 && recentAvgFps < 24 && lowerTier !== null;

  const sparkPoints =
    hist.length >= 2
      ? hist
          .map((fps, i) => {
            const x = (i / (hist.length - 1)) * 180;
            const y = 26 - (Math.min(180, Math.max(0, fps)) / 180) * 24;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(' ')
      : '';

  const vendorStyle = getVendorStyle(gpuProfile?.vendor ?? 'unknown');
  const displayModel =
    gpuProfile?.modelName ||
    (adapterSummary?.description && adapterSummary.description !== 'WebGPU Hardware Adapter'
      ? adapterSummary.description
      : 'WebGPU Hardware GPU');
  const isUsingRecommended = gpuProfile ? qualityTier === gpuProfile.recommendedTier : true;

  // Build calibration pill list including any SKU-specific VRAM variants
  const vramPills = Array.from(
    new Set([
      ...VRAM_CALIBRATION_OPTIONS,
      ...(gpuProfile?.vramVariantsGb ?? []),
      ...(gpuProfile ? [gpuProfile.vramGb] : []),
    ]),
  )
    .filter((v) => v >= 2 && v <= 48)
    .sort((a, b) => a - b)
    .slice(0, 7);

  return (
    <section
      aria-label="WebGPU GPU 识别与科学监控面板"
      className={`pointer-events-auto absolute left-[332px] z-30 max-h-[calc(100%-2rem)] w-[380px] overflow-y-auto rounded-2xl border border-cyan-400/35 bg-slate-950/92 p-3.5 text-xs shadow-2xl shadow-black/75 backdrop-blur-md transition-[bottom] duration-200 ${
        avoidBottomOverlap ? 'bottom-[200px]' : 'bottom-4'
      }`}
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/90 pb-2">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/40 bg-cyan-500/15">
            <Gauge className="h-4 w-4 text-cyan-300" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <h3 className="text-xs font-bold tracking-wide text-white">GPU 智能识别与遥测</h3>
              <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.2 font-mono text-[9px] text-emerald-300">
                {telemetry.timestampQuerySupported ? 'NS TIMESTAMP' : 'CPU FALLBACK'}
              </span>
            </div>
            <p className="max-w-[250px] truncate font-mono text-[10px] text-slate-400">
              当前档位: {preset.label} · DPR≤{preset.maxDpr} · {preset.sampleCount}×MSAA
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          title="关闭 GPU 遥测面板"
          className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800 hover:text-white"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* GPU Hardware Auto-Detection & VRAM Calibration Card */}
      {gpuProfile && (
        <div
          className={`mt-2.5 rounded-xl border ${vendorStyle.borderClass} bg-slate-900/80 p-2.5`}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <span
                  className={`rounded border px-1.5 py-0.2 font-mono text-[9px] font-bold tracking-wider ${vendorStyle.badgeClass}`}
                >
                  {vendorStyle.label}
                </span>
                <span className="rounded border border-slate-700/90 bg-slate-800/80 px-1.5 py-0.2 text-[9px] text-slate-300">
                  {getFormFactorLabel(gpuProfile.formFactor)}
                </span>
                {gpuProfile.architectureLabel && gpuProfile.architectureLabel !== 'Unknown' && (
                  <span className="font-mono text-[9px] text-slate-400">
                    {gpuProfile.architectureLabel}
                  </span>
                )}
              </div>
              <div
                className="mt-1 truncate font-mono text-[11px] font-bold text-white"
                title={displayModel}
              >
                {displayModel}
              </div>
            </div>

            <div className="shrink-0 text-right font-mono">
              <div className="text-xs font-bold text-cyan-200">{gpuProfile.vramGb} GB</div>
              <div className="text-[9px] text-slate-400">
                {getVramSourceLabel(gpuProfile.vramSource)}
              </div>
            </div>
          </div>

          {/* VRAM Budget Progress Bar */}
          <div className="mt-2">
            <div className="flex items-center justify-between font-mono text-[9px] text-slate-400">
              <span>显存占用 / 显存容量</span>
              <span>
                <span className="text-violet-300">{vramMb.toFixed(0)} MB</span> /{' '}
                {gpuProfile.vramGb} GB ({vramUsagePct.toFixed(1)}%)
              </span>
            </div>
            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                style={{ width: `${Math.max(2, vramUsagePct)}%` }}
                className={`h-full rounded-full transition-all duration-300 ${
                  vramUsagePct > 75
                    ? 'bg-rose-400'
                    : vramUsagePct > 45
                      ? 'bg-amber-400'
                      : 'bg-gradient-to-r from-cyan-400 to-violet-400'
                }`}
              />
            </div>
          </div>

          {/* Auto-Recommended Tier Status + Restore Button */}
          <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-2 py-1.5">
            <div className="flex min-w-0 items-center gap-1.5 text-[10px]">
              <Sparkles className="h-3 w-3 shrink-0 text-emerald-400" />
              <span className="truncate text-slate-300">
                推荐档位:{' '}
                <strong className="text-emerald-300">
                  {QUALITY_PRESETS[gpuProfile.recommendedTier].label}
                </strong>
                {isUsingRecommended ? ' (已自动启用)' : ''}
              </span>
            </div>
            {!isUsingRecommended && (
              <button
                type="button"
                onClick={() => onQualityTierChange(gpuProfile.recommendedTier)}
                className="flex shrink-0 cursor-pointer items-center gap-1 rounded border border-emerald-500/45 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200 transition hover:bg-emerald-500/25"
              >
                <RotateCcw className="h-2.5 w-2.5" />
                <span>恢复推荐</span>
              </button>
            )}
          </div>

          {/* VRAM Calibration Pills (for multi-VRAM SKUs or privacy-masked browser strings) */}
          <div className="mt-2 flex items-center justify-between gap-1.5">
            <span
              className="shrink-0 text-[9px] text-slate-400"
              title="浏览器 WebGPU 不直接暴露精确显存；若同型号存在多显存版本（如 8G/12G/16G），可点击此处手动校准并重算档位"
            >
              显存校准:
            </span>
            <div className="flex flex-wrap items-center justify-end gap-1 font-mono">
              {vramPills.map((gb) => {
                const active = gpuProfile.vramGb === gb;
                return (
                  <button
                    key={gb}
                    type="button"
                    onClick={() => onOverrideVramGb(gb)}
                    title={`将显存校准为 ${gb} GB 并自动重新匹配最佳画质档位`}
                    className={`cursor-pointer rounded px-1.5 py-0.5 text-[9px] transition ${
                      active
                        ? 'border border-cyan-400/60 bg-cyan-500/20 font-bold text-cyan-100'
                        : 'border border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-600 hover:text-slate-200'
                    }`}
                  >
                    {gb}G
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Low FPS Adaptive Downshift Hint */}
      {showLowFpsSuggestion && lowerTier && (
        <div className="mt-2 flex items-center justify-between gap-2 rounded-xl border border-amber-500/40 bg-amber-500/12 px-2.5 py-1.5 text-[10px] text-amber-200">
          <div className="flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>
              持续低帧率 ({recentAvgFps.toFixed(0)} FPS)，建议降至{' '}
              <strong>{QUALITY_PRESETS[lowerTier].label}</strong>
            </span>
          </div>
          <button
            type="button"
            onClick={() => onQualityTierChange(lowerTier)}
            className="shrink-0 cursor-pointer rounded-md border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 font-semibold text-amber-100 transition hover:bg-amber-500/35"
          >
            一键降档
          </button>
        </div>
      )}

      {/* Top KPI Row: FPS + Total GPU ms + VRAM */}
      <div className="mt-2.5 grid grid-cols-3 gap-1.5 font-mono">
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 px-2.5 py-1.5">
          <div className="flex items-center justify-between text-[9px] text-slate-400">
            <span>实时帧率</span>
            <Activity className="h-3 w-3 text-emerald-400" />
          </div>
          <div className="mt-0.5 text-sm font-bold text-emerald-300">
            {telemetry.fps} <span className="text-[10px] font-normal text-slate-500">FPS</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 px-2.5 py-1.5">
          <div className="flex items-center justify-between text-[9px] text-slate-400">
            <span>GPU 合计</span>
            <Cpu className="h-3 w-3 text-cyan-400" />
          </div>
          <div className="mt-0.5 text-sm font-bold text-cyan-200">
            {totalGpuMs.toFixed(2)} <span className="text-[10px] font-normal text-slate-500">ms</span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 px-2.5 py-1.5">
          <div className="text-[9px] text-slate-400">显存占用</div>
          <div className="mt-0.5 text-sm font-bold text-violet-300">
            {vramMb.toFixed(0)} <span className="text-[10px] font-normal text-slate-500">MB</span>
          </div>
        </div>
      </div>

      {/* Per-Pass Millisecond Bar Chart (All 6 Timestamp Query Ranges) */}
      <div className="mt-2.5 rounded-xl border border-slate-800/90 bg-slate-900/60 p-2.5">
        <div className="mb-2 flex items-center justify-between text-[10px]">
          <span className="font-semibold text-slate-200">
            各 Pass 毫秒耗时 ({physicsMode.toUpperCase()})
          </span>
          <span className="font-mono text-[9px] text-slate-400">
            60 FPS 预算线: 16.67 ms
          </span>
        </div>

        <div className="relative flex flex-col gap-1.5">
          {/* 16.67ms 60fps reference line */}
          <div
            style={{ left: `${Math.min(98, budgetPct)}%` }}
            className="pointer-events-none absolute top-0 bottom-0 z-10 w-px border-r border-dashed border-emerald-400/45"
          />
          {rows.map((row) => {
            const widthPct = Math.min(100, (row.ms / scaleMaxMs) * 100);
            return (
              <div key={row.id} className="flex flex-col gap-0.5">
                <div className="flex items-center justify-between font-mono text-[10px]">
                  <span className="text-slate-300">
                    {row.label}{' '}
                    <span className="text-[9px] text-slate-500">{row.slots}</span>
                  </span>
                  <span className={`font-semibold ${row.ms > 0.004 ? row.textClass : 'text-slate-600'}`}>
                    {row.ms.toFixed(2)} ms
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800/90">
                  <div
                    style={{ width: `${Math.max(row.ms > 0.004 ? 2 : 0, widthPct)}%` }}
                    className={`h-full rounded-full transition-all duration-150 ${row.barClass}`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Scientific Numerical Stability Bar: Mass Conservation Error + CFL + FPS Sparkline */}
      <div className="mt-2.5 grid grid-cols-2 gap-2">
        <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 px-2.5 py-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span>质量守恒误差</span>
            {massOk ? (
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
            ) : (
              <CheckCircle2 className="h-3.5 w-3.5 text-amber-400" />
            )}
          </div>
          <div className={`mt-0.5 font-mono text-sm font-bold ${massOk ? 'text-emerald-300' : 'text-amber-300'}`}>
            {stats.massErrorPercent.toFixed(4)}%
          </div>
          <div className="font-mono text-[9px] text-slate-500">
            {massOk ? 'PASS (< 0.10% 守恒)' : '高瞬态汇流中'}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 px-2.5 py-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span>数值稳定 CFL 数</span>
            <span
              className={`rounded px-1 font-mono text-[9px] ${
                cflOk ? 'bg-emerald-500/20 text-emerald-300' : 'bg-amber-500/20 text-amber-300'
              }`}
            >
              {cflOk ? 'STABLE' : 'HIGH'}
            </span>
          </div>
          <div className="mt-0.5 flex items-baseline justify-between">
            <span className="font-mono text-sm font-bold text-sky-200">{stats.cfl.toFixed(3)}</span>
            {sparkPoints && (
              <svg width="64" height="18" viewBox="0 0 180 28" className="overflow-visible">
                <polyline
                  fill="none"
                  stroke="#34d399"
                  strokeWidth="3"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  points={sparkPoints}
                />
              </svg>
            )}
          </div>
          <div className="font-mono text-[9px] text-slate-500">
            帧周期 {telemetry.frameMs.toFixed(1)} ms
          </div>
        </div>
      </div>
    </section>
  );
}
