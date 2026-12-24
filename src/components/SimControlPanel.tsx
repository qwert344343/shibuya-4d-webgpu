/**
 * Shibuya-4D WebGPU — Industrial Sci-Fi SWE Simulation Control Panel
 * Left floating HUD for Chicago Design Storm presets, live SVG rainfall hyetograph,
 * simulation clock, playback/speed/substeps/reset controls, and 3-mode water visualization switcher.
 */

import { useMemo, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  CloudRain,
  Droplets,
  Eye,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  Sparkles,
  Waves,
  Wind,
} from 'lucide-react';
import {
  RAIN_PRESETS,
  STORM_DURATION_MIN,
  sampleHyetographCurve,
} from '../engine/SWESolver';
import type {
  ParticleDensityTier,
  PassTelemetry,
  RainPresetId,
  ShibuyaManifest,
  SweSimConfig,
  WaterRenderMode,
} from '../types/sim';

export interface SimControlPanelProps {
  manifest: ShibuyaManifest | null;
  config: SweSimConfig;
  telemetry: PassTelemetry;
  topOffsetClass?: string;
  particlesEnabled: boolean;
  particleCount: ParticleDensityTier;
  coupledMode?: boolean;
  onToggleRunning: () => void;
  onSpeedChange: (speed: 1 | 5 | 20) => void;
  onSubstepsChange: (substeps: number) => void;
  onRainPresetChange: (preset: RainPresetId) => void;
  onCustomRainChange: (mmh: number) => void;
  onWaterModeChange: (mode: WaterRenderMode) => void;
  onToggleParticles: () => void;
  onParticleCountChange: (count: ParticleDensityTier) => void;
  onReset: () => void;
}

const WATER_PARTICLE_TIERS: readonly { count: ParticleDensityTier; label: string; tag: string }[] = [
  { count: 100000, label: '100k', tag: 'Eco' },
  { count: 250000, label: '250k', tag: 'Balanced' },
  { count: 500000, label: '500k', tag: 'Ultra' },
  { count: 1000000, label: '1M', tag: 'Extreme' },
];

const SPEED_OPTIONS: readonly (1 | 5 | 20)[] = [1, 5, 20];
const SUBSTEP_OPTIONS_ULTRA: readonly number[] = [4, 6, 8, 10, 12];
const SUBSTEP_OPTIONS_MVP: readonly number[] = [4, 6, 8];

const WATER_MODES: readonly {
  id: WaterRenderMode;
  label: string;
  hint: string;
}[] = [
  { id: 'optical', label: '真实光学', hint: 'Beer-Lambert 吸光 · 菲涅尔 · 急流泡沫' },
  { id: 'depth_ramp', label: '水深色带', hint: 'GIS 浸水等级（青→蓝→橙→红）' },
  { id: 'velocity_ramp', label: '流速热力', hint: '地表汇流速度场（m/s）' },
];

function formatSimClock(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec));
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = s % 60;
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

export function SimControlPanel({
  manifest,
  config,
  telemetry,
  topOffsetClass = 'top-3',
  particlesEnabled,
  particleCount,
  coupledMode = false,
  onToggleRunning,
  onSpeedChange,
  onSubstepsChange,
  onRainPresetChange,
  onCustomRainChange,
  onWaterModeChange,
  onToggleParticles,
  onParticleCountChange,
  onReset,
}: SimControlPanelProps) {
  const [collapsed, setCollapsed] = useState(false);

  const activePreset = useMemo(
    () => RAIN_PRESETS.find((p) => p.id === config.rainPreset) ?? RAIN_PRESETS[2],
    [config.rainPreset],
  );

  // Hyetograph SVG geometry (memoized per preset/custom intensity)
  const chart = useMemo(() => {
    const W = 264;
    const H = 92;
    const padL = 26;
    const padR = 6;
    const padT = 8;
    const padB = 18;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 300;

    const pts = sampleHyetographCurve(config.rainPreset, config.customRainMmh, 96);
    const toX = (tMin: number) => padL + (Math.min(Math.max(tMin, 0), STORM_DURATION_MIN) / STORM_DURATION_MIN) * plotW;
    const toY = (mmh: number) => padT + plotH - (Math.min(Math.max(mmh, 0), maxY) / maxY) * plotH;

    const lineCoords = pts.map((p) => `${toX(p.tMin).toFixed(1)},${toY(p.rainMmh).toFixed(1)}`);
    const fullLinePath = `M ${lineCoords.join(' L ')}`;
    const baseY = (padT + plotH).toFixed(1);
    const fullAreaPath = `${fullLinePath} L ${toX(STORM_DURATION_MIN).toFixed(1)},${baseY} L ${toX(0).toFixed(1)},${baseY} Z`;

    return { W, H, padL, padR, padT, padB, plotW, plotH, maxY, pts, toX, toY, fullLinePath, fullAreaPath, baseY };
  }, [config.rainPreset, config.customRainMmh]);

  const currentMin = Math.min(config.simTimeSec / 60, STORM_DURATION_MIN);
  const cursorX = chart.toX(currentMin);
  const cursorY = chart.toY(config.currentRainMmh);
  const sewerY = chart.toY(55);

  const activeWaterInfo =
    WATER_MODES.find((m) => m.id === config.waterRenderMode) ?? WATER_MODES[0];

  if (collapsed) {
    return (
      <aside className={`pointer-events-auto absolute ${topOffsetClass} left-3 z-20`}>
        <button
          type="button"
          onClick={() => setCollapsed(false)}
          title="展开 SWE 仿真控制面板"
          className="flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-500/35 bg-slate-950/85 px-3 py-2 text-xs font-medium text-cyan-200 shadow-xl backdrop-blur-md transition hover:border-cyan-400/60 hover:bg-slate-900/90"
        >
          <CloudRain className="h-4 w-4 text-cyan-400" />
          <span className="font-mono">{formatSimClock(config.simTimeSec)}</span>
          <span className="text-slate-500">·</span>
          <span className="font-mono text-sky-300">{config.currentRainMmh.toFixed(0)} mm/h</span>
          <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
        </button>
      </aside>
    );
  }

  return (
    <aside
      aria-label="SWE 暴雨内涝仿真控制面板"
      className={`pointer-events-auto absolute ${topOffsetClass} left-3 z-20 flex max-h-[calc(100%-3.5rem)] w-[308px] flex-col overflow-hidden rounded-2xl border border-cyan-500/25 bg-slate-950/84 shadow-2xl shadow-black/60 backdrop-blur-md`}
    >
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/90 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/35 bg-cyan-500/15">
            <Waves className="h-4 w-4 text-cyan-300" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <h2 className="text-xs font-bold tracking-wide text-white">SWE 浅水物理引擎</h2>
              <span
                className={`inline-block h-1.5 w-1.5 rounded-full ${
                  config.running ? 'animate-pulse bg-emerald-400' : 'bg-amber-400'
                }`}
              />
            </div>
            <p className="font-mono text-[10px] text-slate-400">
              LISFLOOD-FP · {manifest?.gridSize ?? 2048}² · Δx=
              {(manifest?.cellSize ?? 1.0).toFixed(1)}m
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setCollapsed(true)}
          title="收起控制面板"
          className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800 hover:text-white"
        >
          <ChevronLeft className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex flex-col gap-3 overflow-y-auto p-3.5 text-xs">
        {/* Live Simulation Clock & Instantaneous Rain */}
        <div className="grid grid-cols-2 gap-2">
          <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 px-2.5 py-2">
            <div className="text-[10px] text-slate-400">模拟物理时钟</div>
            <div className="mt-0.5 font-mono text-sm font-bold tracking-wider text-cyan-200">
              {formatSimClock(config.simTimeSec)}
            </div>
            <div className="font-mono text-[9px] text-slate-500">
              / 02:00:00 ({Math.min(100, Math.round((config.simTimeSec / 7200) * 100))}%)
            </div>
          </div>

          <div className="rounded-xl border border-slate-800/90 bg-slate-900/75 px-2.5 py-2">
            <div className="flex items-center justify-between text-[10px] text-slate-400">
              <span>实时降雨率 R(t)</span>
              <CloudRain className="h-3 w-3 text-sky-400" />
            </div>
            <div className="mt-0.5 font-mono text-sm font-bold text-sky-300">
              {config.currentRainMmh.toFixed(1)}
              <span className="ml-1 text-[10px] font-normal text-slate-400">mm/h</span>
            </div>
            <div className="font-mono text-[9px] text-slate-500">
              {telemetry.timestampQuerySupported && telemetry.sweComputeMs > 0
                ? `SWE ${telemetry.sweComputeMs.toFixed(2)} ms/f`
                : `${config.substepsPerFrame} substeps/f`}
            </div>
          </div>
        </div>

        {/* Playback, Speed & Reset Controls */}
        <div className="flex flex-col gap-2 rounded-xl border border-slate-800/80 bg-slate-900/55 p-2.5">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={onToggleRunning}
              title="暂停 / 继续仿真 (快捷键 Space)"
              className={`flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition ${
                config.running
                  ? 'border border-amber-400/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
                  : 'border border-emerald-400/45 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30'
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
              {SPEED_OPTIONS.map((spd) => {
                const active = config.speedMultiplier === spd;
                return (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => onSpeedChange(spd)}
                    title={`倍速 ${spd}× (${spd * 3}s物理/秒)`}
                    className={`cursor-pointer rounded-md px-2 py-1 font-mono text-[11px] font-semibold transition ${
                      active
                        ? 'bg-cyan-500/25 text-cyan-200 shadow-inner shadow-cyan-400/20'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {spd}×
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={onReset}
              title="清空水体并重置时钟 (快捷键 R)"
              className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900 text-slate-300 transition hover:border-rose-400/50 hover:bg-rose-500/15 hover:text-rose-200"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex items-center justify-between pt-0.5 text-[10px] text-slate-400">
            <span className="flex items-center gap-1">
              <Gauge className="h-3 w-3 text-cyan-400/80" />
              <span>每帧 Sub-steps</span>
            </span>
            <div className="flex items-center gap-1">
              {((manifest?.gridSize ?? 2048) >= 2048
                ? SUBSTEP_OPTIONS_ULTRA
                : SUBSTEP_OPTIONS_MVP
              ).map((n) => (
                <button
                  key={n}
                  type="button"
                  onClick={() => onSubstepsChange(n)}
                  className={`cursor-pointer rounded px-1.5 py-0.5 font-mono text-[10px] transition ${
                    config.substepsPerFrame === n
                      ? 'bg-cyan-500/25 text-cyan-200'
                      : 'bg-slate-800/70 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {n}×
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Chicago Design Storm Presets */}
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-slate-200">芝加哥设计暴雨雨型</span>
            <span className="font-mono text-[10px] text-cyan-400/90">
              {config.rainPreset === 'custom'
                ? `恒定 ${config.customRainMmh} mm/h`
                : `2h 总量 ${activePreset.total2hMm.toFixed(0)} mm`}
            </span>
          </div>

          <div className="grid grid-cols-5 gap-1">
            {RAIN_PRESETS.map((preset) => {
              const active = config.rainPreset === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onRainPresetChange(preset.id)}
                  title={preset.description}
                  className={`cursor-pointer rounded-lg border px-1 py-1.5 text-center text-[10px] font-medium transition ${
                    active
                      ? preset.id === 'extreme_2023' || preset.id === '100yr'
                        ? 'border-sky-400/60 bg-sky-500/20 text-sky-100 shadow-[0_0_10px_rgba(56,189,248,0.22)]'
                        : 'border-cyan-400/55 bg-cyan-500/20 text-cyan-100'
                      : 'border-slate-800 bg-slate-900/70 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                  }`}
                >
                  {preset.shortLabel}
                </button>
              );
            })}
          </div>

          <p className="text-[10px] leading-snug text-slate-400">{activePreset.description}</p>

          {/* Custom Constant Rainfall Slider */}
          {config.rainPreset === 'custom' && (
            <div className="rounded-xl border border-cyan-500/25 bg-slate-900/75 p-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-300">恒定降雨强度</span>
                <span className="font-mono font-bold text-cyan-300">
                  {config.customRainMmh.toFixed(0)} mm/h
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={300}
                step={5}
                value={Math.min(300, config.customRainMmh)}
                onChange={(e) => onCustomRainChange(Number(e.target.value))}
                className="mt-2 h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-800 accent-cyan-400"
              />
              <div className="mt-1.5 flex items-center justify-between gap-1 font-mono text-[10px]">
                {[0, 80, 150, 250, 300].map((v) => (
                  <button
                    key={v}
                    type="button"
                    onClick={() => onCustomRainChange(v)}
                    className={`cursor-pointer rounded px-1.5 py-0.5 transition ${
                      Math.round(config.customRainMmh) === v
                        ? 'bg-cyan-500/30 text-cyan-100'
                        : 'bg-slate-800/80 text-slate-400 hover:text-white'
                    }`}
                  >
                    {v}
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Live Chicago Rainfall Hyetograph SVG */}
          <div className="rounded-xl border border-slate-800/90 bg-slate-950/80 p-2">
            <div className="mb-1 flex items-center justify-between font-mono text-[9px] text-slate-400">
              <span>降雨过程线 R(t) [mm/h]</span>
              <span className="text-emerald-400/80">--- 55 mm/h 管网基准</span>
            </div>
            <svg
              viewBox={`0 0 ${chart.W} ${chart.H}`}
              className="h-[92px] w-full overflow-visible"
              role="img"
              aria-label="芝加哥设计暴雨实时进度曲线"
            >
              <defs>
                <linearGradient id="rainFillElapsed" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.55" />
                  <stop offset="100%" stopColor="#0284c7" stopOpacity="0.06" />
                </linearGradient>
                <clipPath id="rainProgressClip">
                  <rect
                    x={chart.padL}
                    y={chart.padT}
                    width={Math.max(0, cursorX - chart.padL)}
                    height={chart.plotH}
                  />
                </clipPath>
              </defs>

              {/* Y Gridlines */}
              {[0, 150, 300].map((val) => {
                const y = chart.toY(val);
                return (
                  <g key={val}>
                    <line
                      x1={chart.padL}
                      y1={y}
                      x2={chart.W - chart.padR}
                      y2={y}
                      stroke="#1e293b"
                      strokeWidth="0.8"
                    />
                    <text
                      x={chart.padL - 4}
                      y={y + 3}
                      textAnchor="end"
                      fill="#64748b"
                      fontSize="8"
                      fontFamily="monospace"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {/* Tokyo ~55mm/h drainage capacity reference line */}
              <line
                x1={chart.padL}
                y1={sewerY}
                x2={chart.W - chart.padR}
                y2={sewerY}
                stroke="#10b981"
                strokeOpacity="0.55"
                strokeWidth="0.9"
                strokeDasharray="3,2.5"
              />

              {/* Full curve subtle background */}
              <path d={chart.fullAreaPath} fill="#0ea5e9" fillOpacity="0.09" />
              {/* Elapsed progress shaded area */}
              <path
                d={chart.fullAreaPath}
                fill="url(#rainFillElapsed)"
                clipPath="url(#rainProgressClip)"
              />
              {/* Curve stroke */}
              <path
                d={chart.fullLinePath}
                fill="none"
                stroke="#38bdf8"
                strokeWidth="1.5"
                strokeLinejoin="round"
              />

              {/* Live Playhead Vertical Line & Pulsing Dot */}
              <line
                x1={cursorX}
                y1={chart.padT}
                x2={cursorX}
                y2={chart.padT + chart.plotH}
                stroke="#22d3ee"
                strokeWidth="1.1"
                strokeDasharray="2,2"
              />
              <circle cx={cursorX} cy={cursorY} r="3.4" fill="#22d3ee" fillOpacity="0.3" />
              <circle cx={cursorX} cy={cursorY} r="2.1" fill="#e0f2fe" stroke="#06b6d4" strokeWidth="1" />

              {/* X Axis Time Ticks */}
              {[0, 30, 60, 90, 120].map((m) => (
                <text
                  key={m}
                  x={chart.toX(m)}
                  y={chart.H - 4}
                  textAnchor="middle"
                  fill="#64748b"
                  fontSize="8"
                  fontFamily="monospace"
                >
                  {m}m
                </text>
              ))}
            </svg>
          </div>
        </div>

        {/* 3-Mode Water Surface Visualization Switcher */}
        <div className="flex flex-col gap-2 border-t border-slate-800/90 pt-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
              <Eye className="h-3.5 w-3.5 text-cyan-400" />
              <span>水面渲染视图</span>
            </span>
            <span className="font-mono text-[9px] text-slate-500">快捷键 V</span>
          </div>

          <div className="grid grid-cols-3 gap-1 rounded-lg border border-slate-800 bg-slate-900/80 p-0.5">
            {WATER_MODES.map((m) => {
              const active = config.waterRenderMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onWaterModeChange(m.id)}
                  className={`flex cursor-pointer items-center justify-center gap-1 rounded-md py-1.5 text-[11px] font-medium transition ${
                    active
                      ? 'bg-cyan-500/25 text-cyan-100 shadow-inner shadow-cyan-400/20'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {m.id === 'optical' && <Droplets className="h-3 w-3" />}
                  {m.id === 'depth_ramp' && <Waves className="h-3 w-3" />}
                  {m.id === 'velocity_ramp' && <Wind className="h-3 w-3" />}
                  <span>{m.label}</span>
                </button>
              );
            })}
          </div>

          <p className="text-[10px] text-slate-400">{activeWaterInfo.hint}</p>

          {/* Dynamic Scientific Color Legend */}
          {config.waterRenderMode === 'optical' && (
            <div className="flex flex-col gap-1">
              <div
                className="h-2 w-full rounded-full"
                style={{
                  background:
                    'linear-gradient(90deg, rgba(41,209,245,0.45) 0%, #0891b2 35%, #0c4a6e 72%, #e0f7ff 100%)',
                }}
              />
              <div className="flex justify-between font-mono text-[9px] text-slate-400">
                <span>浅水 &gt;1.5cm</span>
                <span>深涝 Beer-Lambert</span>
                <span>急流泡沫 &gt;1.2m/s</span>
              </div>
            </div>
          )}

          {config.waterRenderMode === 'depth_ramp' && (
            <div className="flex flex-col gap-1">
              <div
                className="h-2 w-full rounded-full"
                style={{
                  background:
                    'linear-gradient(90deg, #22d3ee 0%, #2563eb 30%, #f97316 62%, #ef4444 85%, #9f1239 100%)',
                }}
              />
              <div className="flex justify-between font-mono text-[9px] text-slate-400">
                <span>0.02m</span>
                <span>0.20m</span>
                <span>0.50m</span>
                <span>1.0m</span>
                <span>2.0m+</span>
              </div>
            </div>
          )}

          {config.waterRenderMode === 'velocity_ramp' && (
            <div className="flex flex-col gap-1">
              <div
                className="h-2 w-full rounded-full"
                style={{
                  background:
                    'linear-gradient(90deg, #145cc7 0%, #0ad1eb 25%, #38f06b 50%, #fcdb1f 75%, #fc3329 100%)',
                }}
              />
              <div className="flex justify-between font-mono text-[9px] text-slate-400">
                <span>0.0</span>
                <span>0.55</span>
                <span>1.1</span>
                <span>1.65</span>
                <span>2.2+ m/s</span>
              </div>
            </div>
          )}
        </div>

        {/* GPU Fluid Ribbon Particles (Water Streamlines in SWE / Wind Ribbons in Coupled) */}
        <div className="flex flex-col gap-2 rounded-xl border border-cyan-500/25 bg-cyan-950/20 p-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold text-cyan-100">
              <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
              <span>{coupledMode ? '台风风场丝带粒子' : '水流流速丝带粒子'}</span>
            </span>
            <button
              type="button"
              onClick={onToggleParticles}
              title="开关 GPU 6 节点流线丝带粒子 (快捷键 P)"
              className={`cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold transition ${
                particlesEnabled
                  ? 'border-cyan-400/60 bg-cyan-500/25 text-cyan-100'
                  : 'border-slate-700 bg-slate-900/80 text-slate-400 hover:text-slate-200'
              }`}
            >
              {particlesEnabled ? 'ON · 已开启' : 'OFF · 已关闭'}
            </button>
          </div>

          <div className="grid grid-cols-4 gap-1">
            {WATER_PARTICLE_TIERS.map((tier) => {
              const active = particleCount === tier.count;
              return (
                <button
                  key={tier.count}
                  type="button"
                  disabled={!particlesEnabled}
                  onClick={() => onParticleCountChange(tier.count)}
                  className={`flex cursor-pointer flex-col items-center rounded-lg border py-1 transition disabled:cursor-not-allowed disabled:opacity-45 ${
                    active
                      ? 'border-cyan-400/60 bg-cyan-500/25 text-cyan-100'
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
            <span>{coupledMode ? '1024² 风场 RK2 驱动' : '2048² 浅水流速贴地流线'}</span>
            <span className="text-cyan-300">
              {telemetry.timestampQuerySupported && telemetry.particleComputeMs > 0
                ? `${telemetry.particleComputeMs.toFixed(2)} ms/f`
                : '快捷键 P'}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}
