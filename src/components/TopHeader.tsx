/**
 * Shibuya-4D WebGPU — Industrial Sci-Fi Top Command Header
 * Displays brand & 2048^2 provenance, physics mode switcher, 4 Shibuya landmark fly-to controls,
 * 24h solar timeline slider, NVIDIA/AMD auto-detected 4-tier quality switcher (Eco/Balanced/Ultra/Extreme),
 * basemap toggle, and live GPU/FPS/VRAM telemetry.
 */

import {
  Activity,
  Clapperboard,
  CloudLightning,
  CloudRain,
  Compass,
  Cpu,
  Flame,
  Gauge,
  Layers,
  Leaf,
  Map as MapIcon,
  Moon,
  Radio,
  Sparkles,
  Sun,
  Sunrise,
  Sunset,
  Wind,
  Zap,
} from 'lucide-react';
import { SHIBUYA_CAMERA_PRESETS } from '../engine/CameraController';
import { QUALITY_PRESETS, QUALITY_TIER_ORDER } from '../engine/GpuProfiler';
import type {
  BasemapMode,
  CameraPreset,
  GpuHardwareProfile,
  GpuVendor,
  PassTelemetry,
  PhysicsMode,
  RenderQualityTier,
  ShibuyaManifest,
} from '../types/sim';

export interface TopHeaderProps {
  manifest: ShibuyaManifest | null;
  telemetry: PassTelemetry;
  physicsMode: PhysicsMode;
  basemapMode: BasemapMode;
  hasOrthoTexture: boolean;
  activePreset: CameraPreset['id'] | null;
  qualityTier: RenderQualityTier;
  gpuProfile: GpuHardwareProfile | null;
  sunHour: number;
  vramBytes: number;
  loadTimeMs: number;
  telemetryPanelOpen: boolean;
  storyModeActive: boolean;
  onPhysicsModeChange: (mode: PhysicsMode) => void;
  onBasemapChange: (mode: BasemapMode) => void;
  onSelectPreset: (presetId: CameraPreset['id']) => void;
  onQualityTierChange: (tier: RenderQualityTier) => void;
  onSunHourChange: (hour: number) => void;
  onToggleTelemetryPanel: () => void;
  onToggleStoryMode: () => void;
}

function formatSunHour(hour: number): string {
  const normalized = ((hour % 24) + 24) % 24;
  const hh = Math.floor(normalized);
  const mm = Math.floor((normalized - hh) * 60);
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

function getVendorChipStyle(vendor: GpuVendor): {
  tag: string;
  badgeClass: string;
} {
  switch (vendor) {
    case 'nvidia':
      return {
        tag: 'NV',
        badgeClass: 'border-lime-400/50 bg-lime-500/18 text-lime-300',
      };
    case 'amd':
      return {
        tag: 'AMD',
        badgeClass: 'border-rose-400/50 bg-rose-500/18 text-rose-300',
      };
    case 'intel':
      return {
        tag: 'INTEL',
        badgeClass: 'border-sky-400/50 bg-sky-500/18 text-sky-300',
      };
    case 'apple':
      return {
        tag: 'APPLE',
        badgeClass: 'border-slate-300/45 bg-slate-400/15 text-slate-200',
      };
    case 'software':
      return {
        tag: 'SW',
        badgeClass: 'border-amber-400/50 bg-amber-500/18 text-amber-300',
      };
    default:
      return {
        tag: 'GPU',
        badgeClass: 'border-cyan-400/45 bg-cyan-500/15 text-cyan-200',
      };
  }
}

function compactModelName(profile: GpuHardwareProfile): string {
  return profile.modelName
    .replace(/^NVIDIA\s+GeForce\s+/i, '')
    .replace(/^NVIDIA\s+/i, '')
    .replace(/^AMD\s+Radeon\s+/i, '')
    .replace(/^AMD\s+/i, '')
    .replace(/^Intel\s+/i, '')
    .replace(/\s+Graphics$/i, '')
    .trim();
}

const TIER_BUTTON_STYLES: Record<
  RenderQualityTier,
  { activeClass: string; icon: typeof Leaf }
> = {
  eco: {
    activeClass: 'bg-emerald-500/25 text-emerald-200 shadow-inner shadow-emerald-400/20',
    icon: Leaf,
  },
  balanced: {
    activeClass: 'bg-sky-500/25 text-sky-200 shadow-inner shadow-sky-400/20',
    icon: Zap,
  },
  ultra: {
    activeClass: 'bg-violet-500/25 text-violet-200 shadow-inner shadow-violet-400/25',
    icon: Sparkles,
  },
  extreme: {
    activeClass:
      'bg-gradient-to-r from-fuchsia-500/30 to-amber-500/25 text-fuchsia-100 shadow-inner shadow-fuchsia-400/25',
    icon: Flame,
  },
};

export function TopHeader({
  manifest,
  telemetry,
  physicsMode,
  basemapMode,
  hasOrthoTexture,
  activePreset,
  qualityTier,
  gpuProfile,
  sunHour,
  vramBytes,
  loadTimeMs,
  telemetryPanelOpen,
  storyModeActive,
  onPhysicsModeChange,
  onBasemapChange,
  onSelectPreset,
  onQualityTierChange,
  onSunHourChange,
  onToggleTelemetryPanel,
  onToggleStoryMode,
}: TopHeaderProps) {
  const fpsColor =
    telemetry.fps >= 55
      ? 'text-emerald-400'
      : telemetry.fps >= 35
        ? 'text-amber-400'
        : 'text-rose-400';

  const vramMb = (vramBytes / (1024 * 1024)).toFixed(0);
  const isNight = sunHour < 5.75 || sunHour > 18.75;
  const isGolden = (sunHour >= 5.75 && sunHour < 8.0) || (sunHour > 16.0 && sunHour <= 18.75);
  const SunIcon = isNight ? Moon : isGolden ? (sunHour < 12 ? Sunrise : Sunset) : Sun;

  const vendorChip = gpuProfile ? getVendorChipStyle(gpuProfile.vendor) : null;
  const shortGpuName = gpuProfile ? compactModelName(gpuProfile) : '';

  return (
    <header className="pointer-events-auto z-20 flex h-14 w-full shrink-0 items-center justify-between gap-1 overflow-x-auto border-b border-cyan-500/20 bg-slate-950/88 px-2.5 shadow-lg shadow-black/40 backdrop-blur-md">
      {/* Brand & Real-Data Provenance */}
      <div className="flex shrink-0 items-center gap-2">
        <div className="flex h-7 w-7 items-center justify-center rounded-lg border border-cyan-400/40 bg-cyan-500/15 shadow-[0_0_16px_rgba(34,211,238,0.22)]">
          <Radio className="h-3.5 w-3.5 text-cyan-300" />
        </div>
        <div className="leading-tight">
          <div className="flex items-center gap-1.5">
            <h1 className="text-xs font-bold tracking-wider whitespace-nowrap text-white xl:text-sm">
              SHIBUYA-4D <span className="font-mono text-cyan-400">WebGPU</span>
            </h1>
            {manifest && (
              <span className="hidden items-center gap-1 rounded border border-emerald-500/35 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-300 2xl:inline-flex">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                {manifest.gridSize}² ({manifest.cellSize.toFixed(1)}m) ·{' '}
                {manifest.buildingCount.toLocaleString()} LoD2
              </span>
            )}
          </div>
          <p className="hidden text-[9px] whitespace-nowrap text-slate-400 2xl:block">
            东京涩谷 4D 物理仿真沙盘 · 智能 GPU 档位适配
          </p>
        </div>
        {/* Keep the demo accessible before the scrollable settings. */}
        <button
          type="button"
          onClick={onToggleStoryMode}
          title="一键启动 5 幕自动演示剧本（约 2.5 分钟，按 Esc 或拖拽随时接管）"
          className={`flex cursor-pointer items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold whitespace-nowrap transition-all ${
            storyModeActive
              ? 'border-amber-400/70 bg-amber-500/25 text-amber-100 shadow-[0_0_14px_rgba(251,191,36,0.35)]'
              : 'border-cyan-400/45 bg-gradient-to-r from-cyan-500/20 to-emerald-500/20 text-cyan-100 shadow-[0_0_12px_rgba(34,211,238,0.2)] hover:border-cyan-300/75 hover:from-cyan-500/30 hover:to-emerald-500/30'
          }`}
        >
          <Clapperboard className="h-3.5 w-3.5" />
          <span>{storyModeActive ? '演示中' : '演示剧本'}</span>
        </button>
      </div>

      {/* Physics Mode Switcher: SWE Flood / LBM Wind / Coupled Typhoon+Flood */}
      <div
        role="group"
        aria-label="物理仿真模式切换"
        className="flex shrink-0 items-center rounded-lg border border-cyan-500/30 bg-slate-900/90 p-0.5 text-[11px] shadow-inner shadow-black/40"
      >
        <button
          type="button"
          onClick={() => onPhysicsModeChange('swe')}
          title="切换至 2048² 暴雨内涝浅水引擎 SWE + 水场流线粒子 (快捷键 M)"
          className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 font-semibold whitespace-nowrap transition-all ${
            physicsMode === 'swe'
              ? 'border border-sky-400/50 bg-sky-500/25 text-sky-100 shadow-[0_0_12px_rgba(56,189,248,0.25)]'
              : 'border border-transparent text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
          }`}
        >
          <CloudRain className="h-3.5 w-3.5" />
          <span>暴雨内涝</span>
        </button>
        <button
          type="button"
          onClick={() => onPhysicsModeChange('lbm')}
          title="切换至 1024² LBM D2Q9 + LES 城市风场与丝带粒子 (快捷键 M)"
          className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 font-semibold whitespace-nowrap transition-all ${
            physicsMode === 'lbm'
              ? 'border border-teal-400/55 bg-teal-500/25 text-teal-100 shadow-[0_0_12px_rgba(45,212,191,0.28)]'
              : 'border border-transparent text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
          }`}
        >
          <Wind className="h-3.5 w-3.5" />
          <span>城市风场</span>
        </button>
        <button
          type="button"
          onClick={() => onPhysicsModeChange('coupled')}
          title="水风双场耦合（台风暴雨并发）：2048² SWE 浅水 + 1024² LBM 风场 + GPU 丝带粒子同屏协同 (快捷键 M)"
          className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 font-semibold whitespace-nowrap transition-all ${
            physicsMode === 'coupled'
              ? 'border border-fuchsia-400/55 bg-gradient-to-r from-sky-500/25 via-teal-500/25 to-fuchsia-500/25 text-fuchsia-100 shadow-[0_0_14px_rgba(232,121,249,0.28)]'
              : 'border border-transparent text-slate-400 hover:bg-slate-800/70 hover:text-slate-200'
          }`}
        >
          <CloudLightning className="h-3.5 w-3.5" />
          <span>双场耦合</span>
        </button>
      </div>

      {/* 4 Shibuya Landmark Camera Presets */}
      <nav
        aria-label="涩谷地标飞行机位"
        className="hidden items-center gap-0.5 rounded-lg border border-slate-800/90 bg-slate-900/75 p-0.5 xl:flex"
      >
        <span className="flex items-center gap-1 px-1.5 text-[10px] font-medium text-slate-400">
          <Compass className="h-3.5 w-3.5 text-cyan-400" />
          机位
        </span>
        {SHIBUYA_CAMERA_PRESETS.map((preset, idx) => {
          const isActive = activePreset === preset.id;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => onSelectPreset(preset.id)}
              title={`快捷键 ${idx + 1}: 飞往${preset.label}`}
              className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-all ${
                isActive
                  ? 'border border-cyan-400/50 bg-cyan-500/20 text-cyan-200 shadow-[0_0_12px_rgba(34,211,238,0.2)]'
                  : 'border border-transparent text-slate-300 hover:bg-slate-800/80 hover:text-white'
              }`}
            >
              <span className="font-mono text-[10px] text-cyan-400/80">{idx + 1}</span>
              <span className="whitespace-nowrap">{preset.label}</span>
            </button>
          );
        })}
      </nav>

      {/* 24h Solar Timeline Slider */}
      <div
        aria-label="24小时太阳时间轴"
        title="拖动调节东京涩谷 24 小时太阳轨迹（实时演化 CSM 级联软阴影与夜景窗格微光）"
        className="flex shrink-0 items-center gap-1.5 rounded-lg border border-amber-500/25 bg-slate-900/80 px-2 py-1"
      >
        <button
          type="button"
          onClick={() => {
            if (sunHour < 11) onSunHourChange(15.2);
            else if (sunHour < 16.5) onSunHourChange(17.5);
            else if (sunHour < 19.5) onSunHourChange(21.5);
            else onSunHourChange(8.5);
          }}
          title="点击切换光照时段（清晨 / 午后 / 黄金日落 / 涩谷夜景）"
          className="flex cursor-pointer items-center gap-1 text-amber-300 transition hover:text-amber-200"
        >
          <SunIcon
            className={`h-3.5 w-3.5 ${
              isNight ? 'text-indigo-300' : isGolden ? 'text-orange-400' : 'text-amber-300'
            }`}
          />
          <span className="w-10 font-mono text-[11px] font-semibold text-slate-100">
            {formatSunHour(sunHour)}
          </span>
        </button>
        <input
          type="range"
          aria-label="24小时太阳时间滑块"
          min={0}
          max={24}
          step={0.1}
          value={sunHour}
          onChange={(e) => onSunHourChange(Number(e.target.value))}
          className="h-1.5 w-12 cursor-pointer appearance-none rounded-full bg-slate-800 accent-amber-400 lg:w-16"
        />
      </div>

      {/* 4-Tier GPU Quality Switcher, Basemap Switcher & Live Telemetry */}
      <div className="flex shrink-0 items-center gap-1.5">
        {/* Adaptive 4-Tier Quality Switcher (Eco / Balanced / Ultra / Extreme) */}
        <div
          role="group"
          aria-label="渲染画质档位"
          className="flex items-center rounded-lg border border-slate-800/90 bg-slate-900/80 p-0.5 text-[11px]"
        >
          {QUALITY_TIER_ORDER.map((tier) => {
            const spec = QUALITY_PRESETS[tier];
            const style = TIER_BUTTON_STYLES[tier];
            const TierIcon = style.icon;
            const isActive = qualityTier === tier;
            const isRecommended = gpuProfile?.recommendedTier === tier;
            return (
              <button
                key={tier}
                type="button"
                onClick={() => onQualityTierChange(tier)}
                title={`${spec.label} (${spec.badge})${isRecommended ? ' ★ 当前显卡自动推荐' : ''}\n${spec.description}`}
                className={`relative flex cursor-pointer items-center gap-1 rounded-md px-1.5 py-1 font-medium whitespace-nowrap transition-all ${
                  isActive ? style.activeClass : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <TierIcon className="h-3 w-3" />
                <span>{spec.shortLabel}</span>
                {isRecommended && (
                  <span
                    className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_6px_rgba(52,211,153,0.9)]"
                    aria-label="硬件自动推荐"
                  />
                )}
              </button>
            );
          })}
        </div>

        {/* Basemap Mode Toggle */}
        <div
          role="group"
          aria-label="底图切换"
          className="flex items-center rounded-lg border border-slate-800/90 bg-slate-900/80 p-0.5 text-[11px]"
        >
          <button
            type="button"
            onClick={() => onBasemapChange('cyber_dark')}
            className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 font-medium whitespace-nowrap transition-all ${
              basemapMode === 'cyber_dark'
                ? 'bg-cyan-500/20 text-cyan-200 shadow-inner shadow-cyan-400/20'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="h-3 w-3" />
            <span>暗黑</span>
          </button>
          <button
            type="button"
            disabled={!hasOrthoTexture}
            onClick={() => onBasemapChange('gsi_ortho')}
            title={
              hasOrthoTexture
                ? '切换 GSI 4096² z=17 超清正射影像 (0.5m/px, 快捷键 B)'
                : '未加载正射影像'
            }
            className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-1 font-medium whitespace-nowrap transition-all disabled:cursor-not-allowed disabled:opacity-40 ${
              basemapMode === 'gsi_ortho'
                ? 'bg-emerald-500/20 text-emerald-200 shadow-inner shadow-emerald-400/20'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <MapIcon className="h-3 w-3" />
            <span>4K影像</span>
          </button>
        </div>

        {/* Live Telemetry & GPU Auto-Detection Chip */}
        <button
          type="button"
          onClick={onToggleTelemetryPanel}
          title={
            gpuProfile
              ? `${gpuProfile.recommendationReason}\n点击展开 GPU 硬件识别、显存校准与各 Pass 遥测面板`
              : '点击展开/收起 GPU Telemetry 科学监控面板'
          }
          className={`flex cursor-pointer items-center gap-1.5 rounded-lg border px-2 py-1 font-mono text-[11px] transition-all ${
            telemetryPanelOpen
              ? 'border-cyan-400/65 bg-cyan-500/18 shadow-[0_0_12px_rgba(34,211,238,0.25)]'
              : 'border-slate-800 bg-slate-900/75 hover:border-cyan-500/45'
          }`}
        >
          {gpuProfile && vendorChip && (
            <div className="hidden items-center gap-1 2xl:flex">
              <span
                className={`rounded border px-1 py-0.2 text-[9px] font-bold tracking-wider ${vendorChip.badgeClass}`}
              >
                {vendorChip.tag}
              </span>
              <span className="max-w-[104px] truncate text-[10px] text-slate-200">
                {shortGpuName}
              </span>
              <span className="text-[10px] text-slate-400">{gpuProfile.vramGb}G</span>
              <span className="text-slate-700">|</span>
            </div>
          )}

          <Gauge className={`h-3.5 w-3.5 ${telemetryPanelOpen ? 'text-cyan-300' : 'text-slate-400'}`} />
          <div className="flex items-center gap-1">
            <Activity className={`h-3.5 w-3.5 ${fpsColor}`} />
            <span className={`font-semibold ${fpsColor}`}>{telemetry.fps}</span>
            <span className="text-slate-500">FPS</span>
          </div>
          <span className="hidden text-slate-700 md:inline">|</span>
          <div className="hidden items-center gap-1 text-slate-300 md:flex">
            <Cpu className="h-3.5 w-3.5 text-cyan-400/80" />
            <span className="whitespace-nowrap">
              {telemetry.timestampQuerySupported && telemetry.renderMs > 0
                ? physicsMode === 'coupled'
                  ? `双场 ${(telemetry.sweComputeMs + telemetry.lbmComputeMs).toFixed(1)} · P ${telemetry.particleComputeMs.toFixed(2)}ms`
                  : physicsMode === 'lbm'
                    ? `LBM ${telemetry.lbmComputeMs.toFixed(1)} · P ${telemetry.particleComputeMs.toFixed(2)}ms`
                    : `SWE ${telemetry.sweComputeMs.toFixed(1)} · R ${telemetry.renderMs.toFixed(1)}ms`
                : `${telemetry.frameMs.toFixed(1)}ms`}
            </span>
          </div>
          {vramBytes > 0 && (
            <>
              <span className="hidden text-slate-700 lg:inline">|</span>
              <div
                className="hidden whitespace-nowrap text-slate-400 lg:block"
                title={`离线资产加载+上传 ${loadTimeMs.toFixed(0)} ms`}
              >
                <span className="text-cyan-300">{vramMb}</span> MB
              </div>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
