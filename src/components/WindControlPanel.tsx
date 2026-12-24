/**
 * Shibuya-4D WebGPU — Industrial Sci-Fi LBM Urban Wind Field Control Panel
 * Left floating HUD for the 1024x1024 D2Q9 + Smagorinsky LES wind solver:
 *   - Interactive 360-deg Wind Direction Compass (click/drag dial + 8 cardinal presets)
 *   - Typhoon-grade Wind Speed slider (5 - 40 m/s) with Beaufort / Typhoon classification
 *   - Dynamic Horizontal Slice Altitude slider z_slice in [2m, 200m] AGL
 *   - Speed (Venturi Channeling) vs Vorticity (Karman Vortex Street) visual toggle + opacity
 *   - Live LBM GPU timestamp telemetry + 1-click 200m skyscraper wake test shortcut
 */

import { useCallback, useRef, useState } from 'react';
import {
  Building2,
  ChevronLeft,
  ChevronRight,
  CloudLightning,
  Compass,
  Eye,
  EyeOff,
  Gauge,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Tornado,
  Wind,
} from 'lucide-react';
import type { LbmWindConfig, ParticleDensityTier, PassTelemetry } from '../types/sim';

export interface WindControlPanelProps {
  config: LbmWindConfig;
  telemetry: PassTelemetry;
  coupledMode?: boolean;
  topOffsetClass?: string;
  builtTowerCount: number;
  demolishedCount: number;
  onToggleRunning: () => void;
  onSubstepsChange: (substeps: number) => void;
  onWindSpeedChange: (speedMs: number) => void;
  onWindDirectionChange: (deg: number) => void;
  onSliceHeightChange: (heightM: number) => void;
  onVisualModeChange: (mode: 'speed' | 'vorticity') => void;
  onSliceOpacityChange: (opacity: number) => void;
  onToggleSliceEnabled: () => void;
  onToggleParticles: () => void;
  onParticleCountChange: (count: ParticleDensityTier) => void;
  onReset: () => void;
  onQuickPlaceTower: () => void;
}

const PARTICLE_TIERS: readonly {
  count: ParticleDensityTier;
  label: string;
  tag: string;
}[] = [
  { count: 100000, label: '100k', tag: 'Eco' },
  { count: 250000, label: '250k', tag: 'Balanced' },
  { count: 500000, label: '500k', tag: 'Ultra' },
  { count: 1000000, label: '1M', tag: 'Extreme' },
];

const SUBSTEP_OPTIONS: readonly number[] = [3, 4, 6, 8];

const SPEED_PRESETS: readonly { speed: number; label: string }[] = [
  { speed: 8, label: '8 m/s' },
  { speed: 18, label: '18 m/s' },
  { speed: 28, label: '28 m/s' },
  { speed: 40, label: '40 台风' },
];

const SLICE_PRESETS: readonly { h: number; label: string }[] = [
  { h: 2, label: '2m' },
  { h: 10, label: '10m' },
  { h: 35, label: '35m' },
  { h: 80, label: '80m' },
  { h: 120, label: '120m' },
  { h: 180, label: '180m' },
];

const CARDINAL_DIRS: readonly { deg: number; short: string }[] = [
  { deg: 0, short: 'N' },
  { deg: 45, short: 'NE' },
  { deg: 90, short: 'E' },
  { deg: 135, short: 'SE' },
  { deg: 180, short: 'S' },
  { deg: 225, short: 'SW' },
  { deg: 270, short: 'W' },
  { deg: 315, short: 'NW' },
];

function classifyWindScale(speedMs: number): { label: string; colorClass: string } {
  if (speedMs < 10.8) {
    return { label: '5级 清风', colorClass: 'text-emerald-300 border-emerald-500/35 bg-emerald-500/10' };
  }
  if (speedMs < 17.2) {
    return { label: '7级 疾风', colorClass: 'text-cyan-300 border-cyan-500/35 bg-cyan-500/10' };
  }
  if (speedMs < 24.5) {
    return { label: '9级 烈风', colorClass: 'text-amber-300 border-amber-500/35 bg-amber-500/10' };
  }
  if (speedMs < 32.7) {
    return { label: '11级 暴风', colorClass: 'text-orange-300 border-orange-500/40 bg-orange-500/15' };
  }
  return { label: '13级 台风', colorClass: 'text-rose-300 border-rose-500/45 bg-rose-500/15' };
}

function describeDirection(deg: number): { zh: string; en: string; toward: string } {
  const norm = ((deg % 360) + 360) % 360;
  const labels = [
    { zh: '北风', en: 'N', toward: 'S' },
    { zh: '东北风', en: 'NE', toward: 'SW' },
    { zh: '东风', en: 'E', toward: 'W' },
    { zh: '东南风', en: 'SE', toward: 'NW' },
    { zh: '南风', en: 'S', toward: 'N' },
    { zh: '西南风', en: 'SW', toward: 'NE' },
    { zh: '西风', en: 'W', toward: 'E' },
    { zh: '西北风', en: 'NW', toward: 'SE' },
  ];
  const idx = Math.round(norm / 45) % 8;
  return labels[idx];
}

function describeSliceLayer(h: number): string {
  if (h <= 4) return '行人呼吸层 · 全街区绕流';
  if (h <= 18) return '街道峡谷层 · 强狭管加速';
  if (h <= 50) return '中低层屋顶 · 街区冠层';
  if (h <= 105) return '高层建筑切面 · 塔楼尾流';
  return '超高层天际线 · 仅摩天楼阻挡';
}

export function WindControlPanel({
  config,
  telemetry,
  coupledMode = false,
  topOffsetClass = 'top-3',
  builtTowerCount,
  demolishedCount,
  onToggleRunning,
  onSubstepsChange,
  onWindSpeedChange,
  onWindDirectionChange,
  onSliceHeightChange,
  onVisualModeChange,
  onSliceOpacityChange,
  onToggleSliceEnabled,
  onToggleParticles,
  onParticleCountChange,
  onReset,
  onQuickPlaceTower,
}: WindControlPanelProps) {
  const [collapsed, setCollapsed] = useState(false);
  const compassRef = useRef<SVGSVGElement | null>(null);
  const draggingCompassRef = useRef(false);

  const scale = classifyWindScale(config.windSpeedMs);
  const dirInfo = describeDirection(config.windDirectionDeg);

  const updateAngleFromPointer = useCallback(
    (clientX: number, clientY: number) => {
      const svg = compassRef.current;
      if (!svg) return;
      const rect = svg.getBoundingClientRect();
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.5;
      const dx = clientX - cx;
      const dy = clientY - cy;
      // 0 deg = North (top, -Y), 90 deg = East (+X), clockwise
      const rad = Math.atan2(dx, -dy);
      const deg = Math.round((((rad * 180) / Math.PI) + 360) % 360);
      onWindDirectionChange(deg);
    },
    [onWindDirectionChange],
  );

  const handleCompassPointerDown = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      draggingCompassRef.current = true;
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic event
      }
      updateAngleFromPointer(e.clientX, e.clientY);
    },
    [updateAngleFromPointer],
  );

  const handleCompassPointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (!draggingCompassRef.current) return;
      updateAngleFromPointer(e.clientX, e.clientY);
    },
    [updateAngleFromPointer],
  );

  const handleCompassPointerUp = useCallback((e: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingCompassRef.current) return;
    draggingCompassRef.current = false;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  }, []);

  // Compass arrow geometry: wind blows FROM `windDirectionDeg` toward `windDirectionDeg + 180`
  const fromRad = ((config.windDirectionDeg - 90) * Math.PI) / 180;
  const fromX = 56 + Math.cos(fromRad) * 39;
  const fromY = 56 + Math.sin(fromRad) * 39;
  const toX = 56 - Math.cos(fromRad) * 34;
  const toY = 56 - Math.sin(fromRad) * 34;

  if (collapsed) {
    return (
      <aside className={`pointer-events-auto absolute ${topOffsetClass} left-3 z-20`}>
        <button
          type="button"
          onClick={() => setCollapsed(false)}
          title="展开 LBM 城市风场与丝带粒子控制面板"
          className="flex cursor-pointer items-center gap-2 rounded-xl border border-teal-400/40 bg-slate-950/88 px-3 py-2 text-xs font-medium text-teal-200 shadow-xl backdrop-blur-md transition hover:border-teal-300/60 hover:bg-slate-900/90"
        >
          <Wind className="h-4 w-4 text-teal-300" />
          <span className="font-mono">{config.windSpeedMs.toFixed(0)} m/s</span>
          <span className="text-slate-500">·</span>
          <span className="font-mono text-cyan-300">z={config.sliceHeightM.toFixed(0)}m</span>
          <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
        </button>
      </aside>
    );
  }

  const particleVramMb = ((config.particleCount * 128) / (1024 * 1024)).toFixed(0);

  return (
    <aside
      aria-label="LBM 城市风场求解器控制面板"
      className={`pointer-events-auto absolute ${topOffsetClass} left-3 z-20 flex max-h-[calc(100%-3.5rem)] w-[308px] flex-col overflow-hidden rounded-2xl border ${
        coupledMode ? 'border-fuchsia-500/35' : 'border-teal-500/30'
      } bg-slate-950/86 shadow-2xl shadow-black/60 backdrop-blur-md`}
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/90 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <div
            className={`flex h-7 w-7 items-center justify-center rounded-lg border ${
              coupledMode
                ? 'border-fuchsia-400/45 bg-fuchsia-500/15'
                : 'border-teal-400/40 bg-teal-500/15'
            }`}
          >
            {coupledMode ? (
              <CloudLightning className="h-4 w-4 text-fuchsia-300" />
            ) : (
              <Wind className="h-4 w-4 text-teal-300" />
            )}
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <h2 className="text-xs font-bold tracking-wide text-white">
                {coupledMode ? '水风双场 · 台风风场' : 'LBM 2.5D 城市风场'}
              </h2>
              <span
                className={`inline-block h-1.5 w-1.5 rounded-full ${
                  config.running ? 'animate-pulse bg-teal-400' : 'bg-amber-400'
                }`}
              />
            </div>
            <p className="font-mono text-[10px] text-slate-400">
              D2Q9 + LES · 1024² · {(config.particleCount / 1000).toFixed(0)}k 丝带
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setCollapsed(true)}
          title="收起风场面板"
          className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800 hover:text-white"
        >
          <ChevronLeft className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex flex-col gap-2.5 overflow-y-auto p-3 text-xs">
        {/* Live Wind Status & LBM GPU Timing */}
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 px-2.5 py-2">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>来流风速 U₀</span>
              <span className={`rounded border px-1 py-0.2 font-mono text-[9px] ${scale.colorClass}`}>
                {scale.label}
              </span>
            </div>
            <div className="mt-0.5 font-mono text-sm font-bold text-teal-200">
              {config.windSpeedMs.toFixed(1)}
              <span className="ml-1 text-[10px] font-normal text-slate-400">m/s</span>
            </div>
            <div className="font-mono text-[9px] text-slate-500">
              {dirInfo.zh} {Math.round(config.windDirectionDeg)}° ({dirInfo.en}→{dirInfo.toward})
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 px-2.5 py-2">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>LBM GPU 耗时</span>
              <Gauge className="h-3 w-3 text-teal-400" />
            </div>
            <div className="mt-0.5 font-mono text-sm font-bold text-cyan-200">
              {telemetry.timestampQuerySupported && telemetry.lbmComputeMs > 0
                ? `${telemetry.lbmComputeMs.toFixed(2)}`
                : '--'}
              <span className="ml-1 text-[10px] font-normal text-slate-400">ms/f</span>
            </div>
            <div className="font-mono text-[9px] text-slate-500">
              迭代 {config.totalSteps.toLocaleString()} 步
            </div>
          </div>
        </div>

        {/* Playback, Substeps & Reset */}
        <div className="flex items-center gap-1.5 rounded-xl border border-slate-800/80 bg-slate-900/55 p-2">
          <button
            type="button"
            onClick={onToggleRunning}
            title="暂停 / 继续 LBM 风场求解 (快捷键 Space)"
            className={`flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
              config.running
                ? 'border border-amber-400/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
                : 'border border-teal-400/45 bg-teal-500/20 text-teal-200 hover:bg-teal-500/30'
            }`}
          >
            {config.running ? (
              <>
                <Pause className="h-3.5 w-3.5" />
                <span>暂停</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5" />
                <span>继续</span>
              </>
            )}
          </button>

          <div className="flex items-center rounded-lg border border-slate-800 bg-slate-950/70 p-0.5">
            {SUBSTEP_OPTIONS.map((n) => (
              <button
                key={n}
                type="button"
                onClick={() => onSubstepsChange(n)}
                title={`每帧迭代 ${n} 步 LBM`}
                className={`cursor-pointer rounded-md px-2 py-1 font-mono text-[10px] font-semibold transition ${
                  config.substepsPerFrame === n
                    ? 'bg-teal-500/25 text-teal-200 shadow-inner shadow-teal-400/20'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {n}×
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onReset}
            title="重置 LBM 分布函数至初始均匀来流 (快捷键 R)"
            className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900 text-slate-300 transition hover:border-rose-400/50 hover:bg-rose-500/15 hover:text-rose-200"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Interactive 360-deg Wind Direction Compass */}
        <div className="flex flex-col gap-2 rounded-xl border border-slate-800/90 bg-slate-900/65 p-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
              <Compass className="h-3.5 w-3.5 text-teal-400" />
              <span>360° 风向罗盘</span>
            </span>
            <span className="font-mono text-[11px] font-bold text-teal-300">
              {Math.round(config.windDirectionDeg)}° · {dirInfo.zh}
            </span>
          </div>

          <div className="flex items-center gap-3">
            {/* Draggable SVG Compass Dial */}
            <svg
              ref={compassRef}
              viewBox="0 0 112 112"
              onPointerDown={handleCompassPointerDown}
              onPointerMove={handleCompassPointerMove}
              onPointerUp={handleCompassPointerUp}
              onPointerCancel={handleCompassPointerUp}
              role="slider"
              aria-label="360度风向罗盘"
              aria-valuemin={0}
              aria-valuemax={359}
              aria-valuenow={Math.round(config.windDirectionDeg)}
              className="h-[92px] w-[92px] shrink-0 cursor-pointer touch-none select-none"
            >
              <defs>
                <marker
                  id="windArrowHead"
                  markerWidth="6"
                  markerHeight="6"
                  refX="4.5"
                  refY="3"
                  orient="auto"
                >
                  <path d="M 0 0.6 L 5.2 3 L 0 5.4 Z" fill="#2dd4bf" />
                </marker>
              </defs>
              {/* Outer ring */}
              <circle
                cx="56"
                cy="56"
                r="49"
                fill="#020617"
                stroke="#1e293b"
                strokeWidth="1.5"
              />
              <circle
                cx="56"
                cy="56"
                r="38"
                fill="none"
                stroke="#0f766e"
                strokeOpacity="0.35"
                strokeWidth="1"
                strokeDasharray="2,3"
              />
              {/* 8 ticks */}
              {CARDINAL_DIRS.map((c) => {
                const rad = ((c.deg - 90) * Math.PI) / 180;
                const r0 = c.deg % 90 === 0 ? 42 : 44;
                const r1 = 48;
                return (
                  <line
                    key={c.short}
                    x1={56 + Math.cos(rad) * r0}
                    y1={56 + Math.sin(rad) * r0}
                    x2={56 + Math.cos(rad) * r1}
                    y2={56 + Math.sin(rad) * r1}
                    stroke={c.deg % 90 === 0 ? '#5eead4' : '#475569'}
                    strokeWidth={c.deg % 90 === 0 ? 1.4 : 1}
                  />
                );
              })}
              {/* Cardinal labels */}
              <text x="56" y="18" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace" fontWeight="bold">
                N
              </text>
              <text x="97" y="59" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace" fontWeight="bold">
                E
              </text>
              <text x="56" y="100" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace" fontWeight="bold">
                S
              </text>
              <text x="15" y="59" textAnchor="middle" fill="#94a3b8" fontSize="8" fontFamily="monospace" fontWeight="bold">
                W
              </text>

              {/* Center dot */}
              <circle cx="56" cy="56" r="2.2" fill="#334155" />

              {/* Wind flow vector (from windward edge -> leeward edge) */}
              <line
                x1={fromX}
                y1={fromY}
                x2={toX}
                y2={toY}
                stroke="#2dd4bf"
                strokeWidth="2.4"
                strokeLinecap="round"
                markerEnd="url(#windArrowHead)"
              />
              {/* Windward origin handle */}
              <circle
                cx={fromX}
                cy={fromY}
                r="4.2"
                fill="#0d9488"
                stroke="#ccfbf1"
                strokeWidth="1.5"
              />
            </svg>

            {/* 8 Quick Cardinal Presets + Fine Slider */}
            <div className="flex flex-1 flex-col gap-1.5">
              <div className="grid grid-cols-4 gap-1">
                {CARDINAL_DIRS.map((c) => {
                  const active = Math.abs(((config.windDirectionDeg - c.deg + 540) % 360) - 180) <= 10;
                  return (
                    <button
                      key={c.short}
                      type="button"
                      onClick={() => onWindDirectionChange(c.deg)}
                      className={`cursor-pointer rounded-md py-1 font-mono text-[10px] font-semibold transition ${
                        active
                          ? 'bg-teal-500/30 text-teal-100 shadow-inner shadow-teal-400/25'
                          : 'bg-slate-800/80 text-slate-400 hover:bg-slate-700/80 hover:text-white'
                      }`}
                    >
                      {c.short}
                    </button>
                  );
                })}
              </div>
              <input
                type="range"
                aria-label="风向角度滑块"
                min={0}
                max={359}
                step={1}
                value={Math.round(config.windDirectionDeg)}
                onChange={(e) => onWindDirectionChange(Number(e.target.value))}
                className="mt-1 h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-teal-400"
              />
              <div className="text-[9px] text-slate-400">
                拖拽罗盘实时切换 360° Zou-He 来流
              </div>
            </div>
          </div>
        </div>

        {/* Typhoon-Grade Wind Speed Slider (5 - 40 m/s) */}
        <div className="flex flex-col gap-1.5 rounded-xl border border-slate-800/90 bg-slate-900/65 p-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-slate-200">台风级来流风速</span>
            <span className="font-mono text-[11px] font-bold text-amber-300">
              {config.windSpeedMs.toFixed(0)} m/s
            </span>
          </div>
          <input
            type="range"
            aria-label="来流风速滑块"
            min={5}
            max={40}
            step={1}
            value={config.windSpeedMs}
            onChange={(e) => onWindSpeedChange(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-amber-400"
          />
          <div className="grid grid-cols-4 gap-1 font-mono text-[10px]">
            {SPEED_PRESETS.map((p) => (
              <button
                key={p.speed}
                type="button"
                onClick={() => onWindSpeedChange(p.speed)}
                className={`cursor-pointer rounded-md py-1 transition ${
                  Math.round(config.windSpeedMs) === p.speed
                    ? p.speed >= 33
                      ? 'bg-rose-500/30 text-rose-100'
                      : 'bg-amber-500/25 text-amber-100'
                    : 'bg-slate-800/80 text-slate-400 hover:text-white'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        {/* Dynamic Horizontal Slice Height Slider z_slice in [2m, 200m] */}
        <div className="flex flex-col gap-1.5 rounded-xl border border-cyan-500/25 bg-slate-900/70 p-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
              <Layers className="h-3.5 w-3.5 text-cyan-400" />
              <span>高度切片 z_slice (AGL)</span>
            </span>
            <span className="font-mono text-xs font-bold text-cyan-300">
              {config.sliceHeightM.toFixed(0)} m
            </span>
          </div>
          <input
            type="range"
            aria-label="切片高度滑块"
            min={2}
            max={200}
            step={1}
            value={config.sliceHeightM}
            onChange={(e) => onSliceHeightChange(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-cyan-400"
          />
          <div className="grid grid-cols-6 gap-1 font-mono text-[10px]">
            {SLICE_PRESETS.map((p) => (
              <button
                key={p.h}
                type="button"
                onClick={() => onSliceHeightChange(p.h)}
                className={`cursor-pointer rounded py-0.5 transition ${
                  Math.round(config.sliceHeightM) === p.h
                    ? 'bg-cyan-500/30 text-cyan-100'
                    : 'bg-slate-800/80 text-slate-400 hover:text-white'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
          <p className="text-[10px] text-cyan-300/80">{describeSliceLayer(config.sliceHeightM)}</p>
        </div>

        {/* GPU Ribbon Streamline Particle Controls */}
        <div className="flex flex-col gap-2 rounded-xl border border-violet-500/30 bg-violet-950/20 p-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-violet-100">
              <Sparkles className="h-3.5 w-3.5 text-violet-300" />
              <span>GPU 流体丝带粒子</span>
            </span>
            <button
              type="button"
              onClick={onToggleParticles}
              title="开关 6 节点 HDR 丝带粒子流线 (快捷键 P)"
              className={`cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold transition ${
                config.particlesEnabled
                  ? 'border-violet-400/60 bg-violet-500/30 text-violet-100 shadow-[0_0_10px_rgba(167,139,250,0.28)]'
                  : 'border-slate-700 bg-slate-900/80 text-slate-400 hover:text-slate-200'
              }`}
            >
              {config.particlesEnabled ? 'ON · 已开启' : 'OFF · 已关闭'}
            </button>
          </div>

          <div className="grid grid-cols-4 gap-1">
            {PARTICLE_TIERS.map((tier) => {
              const active = config.particleCount === tier.count;
              return (
                <button
                  key={tier.count}
                  type="button"
                  disabled={!config.particlesEnabled}
                  onClick={() => onParticleCountChange(tier.count)}
                  className={`flex cursor-pointer flex-col items-center rounded-lg border py-1 transition disabled:cursor-not-allowed disabled:opacity-45 ${
                    active
                      ? 'border-violet-400/60 bg-violet-500/25 text-violet-100 shadow-inner shadow-violet-400/25'
                      : 'border-slate-800 bg-slate-900/75 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  <span className="font-mono text-[11px] font-bold">{tier.label}</span>
                  <span className="text-[9px] opacity-80">{tier.tag}</span>
                </button>
              );
            })}
          </div>

          <div className="flex items-center justify-between font-mono text-[9px] text-slate-400">
            <span>RK2 平流 · 6节点丝带 · {particleVramMb} MB</span>
            <span className="text-violet-300">
              {telemetry.timestampQuerySupported && telemetry.particleComputeMs > 0
                ? `${telemetry.particleComputeMs.toFixed(2)} ms/f`
                : '零拷贝'}
            </span>
          </div>
        </div>

        {/* Visual Mode Toggle (Speed vs Vorticity), Slice Overlay Switch & Opacity */}
        <div className="flex flex-col gap-2 border-t border-slate-800/90 pt-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
              {config.sliceEnabled ? (
                <Eye className="h-3.5 w-3.5 text-teal-400" />
              ) : (
                <EyeOff className="h-3.5 w-3.5 text-slate-500" />
              )}
              <span>风场切片叠加</span>
            </span>
            <button
              type="button"
              onClick={onToggleSliceEnabled}
              title="开关水平风速/涡量切片层（关闭可纯赏 50 万+ HDR 丝带粒子）"
              className={`cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold transition ${
                config.sliceEnabled
                  ? 'border-teal-400/55 bg-teal-500/25 text-teal-100'
                  : 'border-slate-700 bg-slate-900/80 text-slate-400 hover:text-slate-200'
              }`}
            >
              {config.sliceEnabled ? 'ON · 叠加中' : 'OFF · 仅粒子'}
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1 rounded-lg border border-slate-800 bg-slate-900/80 p-0.5">
            <button
              type="button"
              onClick={() => onVisualModeChange('speed')}
              className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-md py-1.5 text-[11px] font-medium transition ${
                config.visualMode === 'speed'
                  ? 'bg-teal-500/25 text-teal-100 shadow-inner shadow-teal-400/20'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Wind className="h-3.5 w-3.5" />
              <span>风速 / 狭管</span>
            </button>
            <button
              type="button"
              onClick={() => onVisualModeChange('vorticity')}
              className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-md py-1.5 text-[11px] font-medium transition ${
                config.visualMode === 'vorticity'
                  ? 'bg-rose-500/25 text-rose-100 shadow-inner shadow-rose-400/20'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Tornado className="h-3.5 w-3.5" />
              <span>涡量 / 涡街</span>
            </button>
          </div>

          {/* Dynamic Colorbar Legend */}
          {config.visualMode === 'speed' ? (
            <div className="flex flex-col gap-1">
              <div
                className="h-2 w-full rounded-full"
                style={{
                  background:
                    'linear-gradient(90deg, #0a164d 0%, #1862e1 22%, #0ec4e8 42%, #29d675 58%, #fad020 75%, #fc561e 90%, #fff0c0 100%)',
                }}
              />
              <div className="flex justify-between font-mono text-[9px] text-slate-400">
                <span>背风静风</span>
                <span>0.7×U₀</span>
                <span>1.0×来流</span>
                <span className="text-amber-300">1.5×+狭管</span>
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-1">
              <div
                className="h-2 w-full rounded-full"
                style={{
                  background:
                    'linear-gradient(90deg, #aef5ff 0%, #1a80fa 25%, #0d1729 50%, #eb2e33 75%, #ffd157 100%)',
                }}
              />
              <div className="flex justify-between font-mono text-[9px] text-slate-400">
                <span className="text-sky-300">−ω 顺时针涡</span>
                <span>无旋</span>
                <span className="text-rose-300">+ω 逆时针涡</span>
              </div>
            </div>
          )}

          {/* Slice Opacity Slider */}
          <div className="flex items-center justify-between gap-2 pt-0.5 text-[10px] text-slate-400">
            <span>切面透明度</span>
            <input
              type="range"
              aria-label="切面透明度滑块"
              min={0.35}
              max={0.95}
              step={0.05}
              value={config.sliceOpacity}
              onChange={(e) => onSliceOpacityChange(Number(e.target.value))}
              className="h-1.5 w-28 cursor-pointer appearance-none rounded-full bg-slate-800 accent-teal-400"
            />
            <span className="w-8 text-right font-mono text-slate-300">
              {Math.round(config.sliceOpacity * 100)}%
            </span>
          </div>
        </div>

        {/* What-If Building Coupling Shortcut */}
        <div className="rounded-xl border border-teal-500/25 bg-teal-950/25 p-2.5">
          <div className="flex items-center justify-between text-[10px] text-teal-200/90">
            <span className="font-semibold">What-If 建筑群风廊耦合</span>
            <span className="font-mono text-slate-400">
              +{builtTowerCount} 建 / -{demolishedCount} 拆
            </span>
          </div>
          <p className="mt-1 text-[10px] leading-snug text-slate-400">
            在风廊放置 200m 新摩天楼或拆楼，LBM 障碍物掩膜 0 延迟更新并生成下游尾流涡旋。
          </p>
          <button
            type="button"
            onClick={onQuickPlaceTower}
            className="mt-2 flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-teal-400/45 bg-teal-500/20 px-2.5 py-1.5 text-[11px] font-semibold text-teal-100 transition hover:bg-teal-500/30"
          >
            <Building2 className="h-3.5 w-3.5" />
            <span>放置 200m 摩天楼测试尾流</span>
          </button>
        </div>
      </div>
    </aside>
  );
}
