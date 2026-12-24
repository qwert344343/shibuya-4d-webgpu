/**
 * Shibuya-4D WebGPU — Main Application Shell
 * Connects native WebGPU SceneRenderer with:
 *   - TopHeader (landmark presets, basemap switcher, FPS/GPU/VRAM telemetry)
 *   - WhatIfToolbar (4 real-time GPU spatial brushes + Hydro Profile + Undo/Clear)
 *   - SimControlPanel (SWE Chicago storm engine & optical/scientific water views)
 *   - AnalyticsPanel (64B GPU tree reduction stats, 26 POI alerts, Baseline A/B comparison)
 *   - ProfileChart (20 Hz live longitudinal hydrological cross-section)
 *   - BottomStatusBar (WGS84 / Local ENU / DEM / Building hover telemetry)
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, CloudRain, Cpu, Loader2, Wind, X } from 'lucide-react';
import { AnalyticsPanel } from './components/AnalyticsPanel';
import { BottomStatusBar, type CursorGeoInfo } from './components/BottomStatusBar';
import { GpuTelemetryPanel } from './components/GpuTelemetryPanel';
import { ProfileChart } from './components/ProfileChart';
import { SimControlPanel } from './components/SimControlPanel';
import { SplitCurtainOverlay } from './components/SplitCurtainOverlay';
import { StoryModeOverlay } from './components/StoryModeOverlay';
import { TopHeader } from './components/TopHeader';
import { WhatIfToolbar } from './components/WhatIfToolbar';
import { WindControlPanel } from './components/WindControlPanel';
import { SHIBUYA_CAMERA_PRESETS } from './engine/CameraController';
import type { LoadProgress } from './engine/DataLoader';
import { SceneRenderer } from './engine/SceneRenderer';
import { EMPTY_SIM_STATS } from './engine/StatsReducer';
import { STORY_ACTS, STORY_TOTAL_DURATION_SEC, StoryDirector } from './engine/StoryDirector';
import { EMPTY_TRUTH_METRICS } from './engine/TruthValidator';
import type { GPUAdapterSummary, WebGPUInitError } from './engine/WebGPUContext';
import {
  DEFAULT_WHATIF_PARAMS,
  type BasemapMode,
  type BaselineSnapshot,
  type CameraPreset,
  type CurtainMode,
  type CurtainState,
  type GpuHardwareProfile,
  type LbmWindConfig,
  type ParticleDensityTier,
  type PassTelemetry,
  type PhysicsMode,
  type PoiFloodStatus,
  type ProfileLineData,
  type RainPresetId,
  type RenderQualityTier,
  type ShibuyaManifest,
  type ShibuyaPoi,
  type SimStats,
  type StoryModeState,
  type SweSimConfig,
  type TruthValidationMetrics,
  type WaterRenderMode,
  type WhatIfSummary,
  type WhatIfToolParams,
  type WhatIfToolType,
} from './types/sim';

interface FatalErrorState {
  title: string;
  detail: string;
}

const INITIAL_TELEMETRY: PassTelemetry = {
  fps: 0,
  frameMs: 0,
  sweComputeMs: 0,
  lbmComputeMs: 0,
  particleComputeMs: 0,
  renderMs: 0,
  timestampQuerySupported: false,
};

const INITIAL_SWE_CONFIG: SweSimConfig = {
  running: true,
  speedMultiplier: 20,
  substepsPerFrame: 8,
  rainPreset: '100yr',
  customRainMmh: 120,
  simTimeSec: 0,
  currentRainMmh: 48.3,
  waterRenderMode: 'optical',
};

const INITIAL_LBM_CONFIG: LbmWindConfig = {
  running: true,
  substepsPerFrame: 6,
  windSpeedMs: 18,
  windDirectionDeg: 235,
  sliceHeightM: 10,
  visualMode: 'speed',
  sliceOpacity: 0.58,
  sliceEnabled: true,
  totalSteps: 0,
  particleCount: 500000,
  particlesEnabled: true,
};

const INITIAL_WHATIF_SUMMARY: WhatIfSummary = {
  totalOps: 0,
  floodwallCount: 0,
  builtTowerCount: 0,
  demolishedCount: 0,
  spongeStrokeCount: 0,
  pumpStationCount: 0,
};

const INITIAL_STORY_STATE: StoryModeState = {
  active: false,
  paused: false,
  actIndex: 0,
  totalActs: STORY_ACTS.length,
  actTitle: STORY_ACTS[0].title,
  subtitle: STORY_ACTS[0].subtitle,
  badge: STORY_ACTS[0].badge,
  elapsedSec: 0,
  totalDurationSec: STORY_TOTAL_DURATION_SEC,
  actProgress: 0,
};

const WATER_MODE_ORDER: readonly WaterRenderMode[] = ['optical', 'depth_ramp', 'velocity_ramp'];

declare global {
  interface Window {
    __SHIBUYA_RENDERER__?: SceneRenderer | null;
    __SHIBUYA_STORY__?: StoryDirector | null;
  }
}

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<SceneRenderer | null>(null);
  const storyRef = useRef<StoryDirector | null>(null);
  const pickRafRef = useRef<number | null>(null);
  const pendingPickCoordsRef = useRef<{ x: number; y: number } | null>(null);
  const activeToolPointerIdRef = useRef<number | null>(null);

  const [loadProgress, setLoadProgress] = useState<LoadProgress>({
    stage: '正在启动 WebGPU 渲染底座...',
    fraction: 0.02,
  });
  const [ready, setReady] = useState(false);
  const [fatalError, setFatalError] = useState<FatalErrorState | null>(null);

  const [manifest, setManifest] = useState<ShibuyaManifest | null>(null);
  const [hasOrthoTexture, setHasOrthoTexture] = useState(false);
  const [vramBytes, setVramBytes] = useState(0);
  const [loadTimeMs, setLoadTimeMs] = useState(0);
  const [meshCounts, setMeshCounts] = useState({ vertices: 0, triangles: 0 });

  const [physicsMode, setPhysicsMode] = useState<PhysicsMode>('swe');
  const [coupledTab, setCoupledTab] = useState<'wind' | 'swe'>('wind');
  const [basemapMode, setBasemapMode] = useState<BasemapMode>('cyber_dark');
  const [activePreset, setActivePreset] = useState<CameraPreset['id'] | null>('overview');
  const [qualityTier, setQualityTier] = useState<RenderQualityTier>('ultra');
  const [sunHour, setSunHour] = useState<number>(15.2);
  const [telemetry, setTelemetry] = useState<PassTelemetry>(INITIAL_TELEMETRY);
  const [sweConfig, setSweConfig] = useState<SweSimConfig>(INITIAL_SWE_CONFIG);
  const [lbmConfig, setLbmConfig] = useState<LbmWindConfig>(INITIAL_LBM_CONFIG);
  const [cursorInfo, setCursorInfo] = useState<CursorGeoInfo | null>(null);

  // What-If editing and flood statistics
  const [activeTool, setActiveTool] = useState<WhatIfToolType>('none');
  const [toolParams, setToolParams] = useState<WhatIfToolParams>(DEFAULT_WHATIF_PARAMS);
  const [whatIfSummary, setWhatIfSummary] = useState<WhatIfSummary>(INITIAL_WHATIF_SUMMARY);
  const [simStats, setSimStats] = useState<SimStats>(EMPTY_SIM_STATS);
  const [poiStatuses, setPoiStatuses] = useState<readonly PoiFloodStatus[]>([]);
  const [baseline, setBaseline] = useState<BaselineSnapshot | null>(null);
  const [profileData, setProfileData] = useState<ProfileLineData | null>(null);

  // State (PLATEAU Truth Validation, 3D Split-Screen Curtain, GPU Telemetry & Story Mode)
  const [adapterSummary, setAdapterSummary] = useState<GPUAdapterSummary | null>(null);
  const [gpuProfile, setGpuProfile] = useState<GpuHardwareProfile | null>(null);
  const [gpuBannerVisible, setGpuBannerVisible] = useState(false);
  const [truthMetrics, setTruthMetrics] = useState<TruthValidationMetrics>(EMPTY_TRUTH_METRICS);
  const [truthHeatmapEnabled, setTruthHeatmapEnabled] = useState(false);
  const [curtainState, setCurtainState] = useState<CurtainState>({ mode: 'off', splitX: 0.5 });
  const [telemetryPanelOpen, setTelemetryPanelOpen] = useState(false);
  const [storyState, setStoryState] = useState<StoryModeState>(INITIAL_STORY_STATE);

  // Initialize native WebGPU SceneRenderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let cancelled = false;
    let instance: SceneRenderer | null = null;

    SceneRenderer.create(canvas, {
      onLoadProgress: (p) => {
        if (!cancelled) setLoadProgress(p);
      },
      onTelemetry: (t) => {
        if (!cancelled) {
          setTelemetry(t);
          if (rendererRef.current) {
            setVramBytes(rendererRef.current.getTotalVramBytes());
          }
        }
      },
      onSimConfig: (cfg) => {
        if (!cancelled) setSweConfig(cfg);
      },
      onLbmConfig: (cfg) => {
        if (!cancelled) setLbmConfig(cfg);
      },
      onPhysicsModeChange: (mode) => {
        if (!cancelled) setPhysicsMode(mode);
      },
      onStatsUpdate: (stats, pois) => {
        if (!cancelled) {
          setSimStats(stats);
          setPoiStatuses(pois);
        }
      },
      onTruthMetrics: (metrics) => {
        if (!cancelled) setTruthMetrics(metrics);
      },
      onCurtainChange: (curtain) => {
        if (!cancelled) setCurtainState(curtain);
      },
      onProfileUpdate: (profile) => {
        if (!cancelled) setProfileData(profile);
      },
      onWhatIfSummary: (summary) => {
        if (!cancelled) setWhatIfSummary(summary);
      },
      onPresetChange: (presetId) => {
        if (!cancelled) setActivePreset(presetId);
      },
      onQualityTierChange: (tier) => {
        if (!cancelled) {
          setQualityTier(tier);
          if (rendererRef.current) {
            setVramBytes(rendererRef.current.getTotalVramBytes());
          }
        }
      },
      onGpuProfileChange: (profile) => {
        if (!cancelled) {
          setGpuProfile(profile);
          if (rendererRef.current) {
            setAdapterSummary(rendererRef.current.gpu.adapterSummary);
          }
        }
      },
      onDeviceLost: (reason) => {
        if (!cancelled) {
          setFatalError({
            title: 'WebGPU 图形设备连接中断',
            detail: reason,
          });
        }
      },
    })
      .then((renderer) => {
        if (cancelled) {
          renderer.destroy();
          return;
        }
        instance = renderer;
        rendererRef.current = renderer;
        window.__SHIBUYA_RENDERER__ = renderer;

        const story = new StoryDirector(renderer, {
          onStateChange: (st) => {
            if (!cancelled) setStoryState(st);
          },
          onBasemapSync: (bm) => {
            if (!cancelled) setBasemapMode(bm);
          },
          onSunHourSync: (hr) => {
            if (!cancelled) setSunHour(hr);
          },
          onPhysicsModeSync: (pm) => {
            if (!cancelled) setPhysicsMode(pm);
          },
          onBaselineSync: (snap) => {
            if (!cancelled) setBaseline(snap);
          },
          onTelemetryOpenSync: (open) => {
            if (!cancelled) setTelemetryPanelOpen(open);
          },
          onTruthHeatmapSync: (enabled) => {
            if (!cancelled) setTruthHeatmapEnabled(enabled);
          },
        });
        storyRef.current = story;
        window.__SHIBUYA_STORY__ = story;

        setManifest(renderer.assets.dataset.manifest);
        setAdapterSummary(renderer.gpu.adapterSummary);
        setGpuProfile(renderer.getGpuProfile());
        setQualityTier(renderer.getQualityTier());
        setGpuBannerVisible(true);
        setHasOrthoTexture(renderer.assets.hasOrthoTexture);
        setTruthMetrics(renderer.getTruthMetrics());
        setCurtainState(renderer.getCurtainState());
        setVramBytes(renderer.getTotalVramBytes());
        setLoadTimeMs(renderer.assets.loadTimeMs + renderer.assets.uploadTimeMs);
        setSweConfig(renderer.getSweConfig());
        setLbmConfig(renderer.getLbmConfig());
        setPhysicsMode(renderer.getPhysicsMode());
        setPoiStatuses(renderer.stats.getLatestPoiStatuses());
        setMeshCounts({
          vertices: renderer.assets.buildingsVertexCount,
          triangles: Math.floor(renderer.assets.buildingsIndexCount / 3),
        });
        setReady(true);
        renderer.start();
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const gpuErr = err as Partial<WebGPUInitError>;
        if (gpuErr && typeof gpuErr.title === 'string' && typeof gpuErr.detail === 'string') {
          setFatalError({ title: gpuErr.title, detail: gpuErr.detail });
        } else {
          setFatalError({
            title: 'WebGPU 场景初始化失败',
            detail: err instanceof Error ? err.message : String(err),
          });
        }
      });

    return () => {
      cancelled = true;
      if (pickRafRef.current !== null) {
        cancelAnimationFrame(pickRafRef.current);
        pickRafRef.current = null;
      }
      if (storyRef.current) {
        storyRef.current.destroy();
        storyRef.current = null;
      }
      window.__SHIBUYA_STORY__ = null;
      if (instance) {
        instance.destroy();
        instance = null;
      }
      rendererRef.current = null;
      window.__SHIBUYA_RENDERER__ = null;
    };
  }, []);

  // --- View and simulation controls ---
  const handleBasemapChange = useCallback((mode: BasemapMode) => {
    setBasemapMode(mode);
    rendererRef.current?.setBasemapMode(mode);
  }, []);

  const handleSelectPreset = useCallback((presetId: CameraPreset['id']) => {
    setActivePreset(presetId);
    rendererRef.current?.flyToPreset(presetId);
  }, []);

  const handleQualityTierChange = useCallback((tier: RenderQualityTier) => {
    setQualityTier(tier);
    rendererRef.current?.setQualityTier(tier, true);
    if (rendererRef.current) {
      setVramBytes(rendererRef.current.getTotalVramBytes());
    }
  }, []);

  const handleOverrideVramGb = useCallback((vramGb: number) => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const updated = renderer.overrideVramGb(vramGb, true);
    setGpuProfile(updated);
    setAdapterSummary(renderer.gpu.adapterSummary);
    setQualityTier(renderer.getQualityTier());
    setVramBytes(renderer.getTotalVramBytes());
  }, []);

  // Auto-dismiss startup GPU recognition banner after 7 seconds
  useEffect(() => {
    if (!gpuBannerVisible) return;
    const timer = window.setTimeout(() => setGpuBannerVisible(false), 7000);
    return () => window.clearTimeout(timer);
  }, [gpuBannerVisible]);

  const handleSunHourChange = useCallback((hour: number) => {
    setSunHour(hour);
    rendererRef.current?.setSunHour(hour);
  }, []);

  const handleToggleRunning = useCallback(() => {
    rendererRef.current?.toggleSweRunning();
  }, []);

  const handleSpeedChange = useCallback((speed: 1 | 5 | 20) => {
    rendererRef.current?.setSweSpeedMultiplier(speed);
  }, []);

  const handleSubstepsChange = useCallback((substeps: number) => {
    rendererRef.current?.setSweSubstepsPerFrame(substeps);
  }, []);

  const handleRainPresetChange = useCallback((preset: RainPresetId) => {
    rendererRef.current?.setRainPreset(preset);
  }, []);

  const handleCustomRainChange = useCallback((mmh: number) => {
    rendererRef.current?.setCustomRainMmh(mmh);
  }, []);

  const handleWaterModeChange = useCallback((mode: WaterRenderMode) => {
    rendererRef.current?.setWaterRenderMode(mode);
  }, []);

  const handleResetSwe = useCallback(() => {
    rendererRef.current?.resetSwe();
  }, []);

  // --- Physics Mode & LBM Wind Field Handlers ---
  const handlePhysicsModeChange = useCallback((mode: PhysicsMode) => {
    setPhysicsMode(mode);
    rendererRef.current?.setPhysicsMode(mode);
  }, []);

  const handleToggleLbmRunning = useCallback(() => {
    rendererRef.current?.toggleLbmRunning();
  }, []);

  const handleLbmSubstepsChange = useCallback((substeps: number) => {
    rendererRef.current?.setLbmSubstepsPerFrame(substeps);
  }, []);

  const handleLbmWindSpeedChange = useCallback((speedMs: number) => {
    rendererRef.current?.setLbmWindSpeedMs(speedMs);
  }, []);

  const handleLbmWindDirectionChange = useCallback((deg: number) => {
    rendererRef.current?.setLbmWindDirectionDeg(deg);
  }, []);

  const handleLbmSliceHeightChange = useCallback((heightM: number) => {
    rendererRef.current?.setLbmSliceHeightM(heightM);
  }, []);

  const handleLbmVisualModeChange = useCallback((mode: 'speed' | 'vorticity') => {
    rendererRef.current?.setLbmVisualMode(mode);
  }, []);

  const handleLbmSliceOpacityChange = useCallback((opacity: number) => {
    rendererRef.current?.setLbmSliceOpacity(opacity);
  }, []);

  const handleToggleWindSlice = useCallback(() => {
    rendererRef.current?.toggleWindSliceEnabled();
  }, []);

  const handleToggleParticles = useCallback(() => {
    rendererRef.current?.toggleParticlesEnabled();
  }, []);

  const handleParticleCountChange = useCallback((count: ParticleDensityTier) => {
    rendererRef.current?.setParticleCount(count);
  }, []);

  const handleResetLbm = useCallback(() => {
    rendererRef.current?.resetLbm();
  }, []);

  const handleQuickPlace200mTower = useCallback(() => {
    const renderer = rendererRef.current;
    if (renderer) {
      setToolParams(
        renderer.updateWhatIfParams({
          buildingMode: 'build',
          buildingHeightM: 200,
          buildingWidthM: 45,
          buildingDepthM: 45,
        }),
      );
      renderer.setWhatIfTool('building');
    }
    setActiveTool('building');
  }, []);

  // --- What-If, Baseline A/B & Profile Handlers ---
  const handleSelectTool = useCallback((tool: WhatIfToolType) => {
    setActiveTool(tool);
    rendererRef.current?.setWhatIfTool(tool);
  }, []);

  const handleUpdateToolParams = useCallback((patch: Partial<WhatIfToolParams>) => {
    const renderer = rendererRef.current;
    if (renderer) {
      setToolParams(renderer.updateWhatIfParams(patch));
    } else {
      setToolParams((prev) => ({ ...prev, ...patch }));
    }
  }, []);

  const handleUndoWhatIf = useCallback(() => {
    rendererRef.current?.undoWhatIf();
  }, []);

  const handleClearAllWhatIf = useCallback(() => {
    rendererRef.current?.clearAllWhatIf();
  }, []);

  const handleCaptureBaseline = useCallback(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    setBaseline(renderer.captureBaselineSnapshot());
  }, []);

  const handleRerunAgainstBaseline = useCallback(() => {
    rendererRef.current?.rerunAgainstBaseline();
  }, []);

  const handleClearBaseline = useCallback(() => {
    rendererRef.current?.clearBaselineSnapshot();
    setBaseline(null);
  }, []);

  const handleFlyToPoi = useCallback((poi: ShibuyaPoi) => {
    rendererRef.current?.flyToPoi(poi);
  }, []);

  const handleCloseProfile = useCallback(() => {
    rendererRef.current?.setProfileSegment(null);
    setProfileData(null);
  }, []);

  // --- PLATEAU Truth Validation, 3D Split-Screen Curtain, GPU Telemetry & Story Mode ---
  const handleToggleTruthHeatmap = useCallback(() => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    const next = !renderer.isTruthHeatmapEnabled();
    renderer.setTruthHeatmapEnabled(next);
    setTruthHeatmapEnabled(next);
  }, []);

  const handleCurtainModeChange = useCallback((mode: CurtainMode) => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    if (mode === 'baseline_vs_whatif' && !renderer.stats.getBaselineSnapshot()) {
      setBaseline(renderer.captureBaselineSnapshot());
    }
    renderer.setCurtainMode(mode);
    if (mode !== 'off') {
      setTruthHeatmapEnabled(false);
    }
    setCurtainState(renderer.getCurtainState());
  }, []);

  const handleCurtainSplitXChange = useCallback((splitX: number) => {
    const renderer = rendererRef.current;
    if (!renderer) return;
    renderer.setCurtainSplitX(splitX);
    setCurtainState(renderer.getCurtainState());
  }, []);

  const handleToggleTelemetryPanel = useCallback(() => {
    setTelemetryPanelOpen((prev) => !prev);
  }, []);

  const handleToggleStoryMode = useCallback(() => {
    const story = storyRef.current;
    if (!story) return;
    if (story.isActive()) {
      story.stop();
    } else {
      story.start(0);
    }
  }, []);

  const handleStoryTogglePause = useCallback(() => {
    storyRef.current?.togglePause();
  }, []);

  const handleStoryJumpAct = useCallback((actIndex: number) => {
    storyRef.current?.jumpToAct(actIndex);
  }, []);

  const handleStoryStop = useCallback(() => {
    storyRef.current?.stop();
  }, []);

  // Keyboard shortcuts: 1-4 landmark fly-to, B basemap, Space play/pause, R reset, V water view, Esc exit tool, Ctrl+Z undo
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) {
        e.preventDefault();
        rendererRef.current?.undoWhatIf();
        return;
      }
      if (e.key === 'Escape') {
        if (storyRef.current?.isActive()) {
          storyRef.current.stop();
          return;
        }
        setActiveTool('none');
        rendererRef.current?.setWhatIfTool('none');
        return;
      }
      if (e.key >= '1' && e.key <= '4') {
        const idx = Number(e.key) - 1;
        const preset = SHIBUYA_CAMERA_PRESETS[idx];
        if (preset) handleSelectPreset(preset.id);
      } else if (e.key === 'b' || e.key === 'B') {
        if (hasOrthoTexture) {
          setBasemapMode((prev) => {
            const next: BasemapMode = prev === 'cyber_dark' ? 'gsi_ortho' : 'cyber_dark';
            rendererRef.current?.setBasemapMode(next);
            return next;
          });
        }
      } else if (e.key === 'm' || e.key === 'M') {
        const renderer = rendererRef.current;
        if (renderer) {
          const cur = renderer.getPhysicsMode();
          const next: PhysicsMode = cur === 'swe' ? 'lbm' : cur === 'lbm' ? 'coupled' : 'swe';
          setPhysicsMode(next);
          renderer.setPhysicsMode(next);
        }
      } else if (e.key === 'p' || e.key === 'P') {
        rendererRef.current?.toggleParticlesEnabled();
      } else if (e.code === 'Space') {
        e.preventDefault();
        const renderer = rendererRef.current;
        if (renderer) {
          const mode = renderer.getPhysicsMode();
          if (mode === 'lbm') renderer.toggleLbmRunning();
          else if (mode === 'swe') renderer.toggleSweRunning();
          else {
            const nextRun = !renderer.getLbmConfig().running;
            renderer.setLbmRunning(nextRun);
            renderer.setSweRunning(nextRun);
          }
        }
      } else if (e.key === 'r' || e.key === 'R') {
        const renderer = rendererRef.current;
        if (renderer) {
          const mode = renderer.getPhysicsMode();
          if (mode === 'lbm') renderer.resetLbm();
          else if (mode === 'swe') renderer.resetSwe();
          else {
            renderer.resetSwe();
            renderer.resetLbm();
          }
        }
      } else if (e.key === 'v' || e.key === 'V') {
        const renderer = rendererRef.current;
        if (renderer) {
          if (renderer.getPhysicsMode() === 'lbm') {
            const next = renderer.getLbmConfig().visualMode === 'speed' ? 'vorticity' : 'speed';
            renderer.setLbmVisualMode(next);
          } else {
            const cur = renderer.getSweConfig().waterRenderMode;
            const next =
              WATER_MODE_ORDER[(WATER_MODE_ORDER.indexOf(cur) + 1) % WATER_MODE_ORDER.length];
            renderer.setWaterRenderMode(next);
          }
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleSelectPreset, hasOrthoTexture]);

  // --- Canvas Pointer Interaction: Ray-DEM Hover + What-If Editing / Profile Line Dragging ---
  const handleCanvasPointerDown = useCallback((e: React.PointerEvent<HTMLCanvasElement>) => {
    // Allow instant manual takeover by clicking/dragging the 3D viewport during Story Mode
    if (storyRef.current?.isActive()) {
      storyRef.current.stop();
    }
    const canvas = canvasRef.current;
    const renderer = rendererRef.current;
    if (!canvas || !renderer) return;

    // Only intercept plain Left-button when a What-If tool or Profile tool is active
    if (e.button !== 0 || e.altKey || renderer.getWhatIfTool() === 'none') return;

    const rect = canvas.getBoundingClientRect();
    const pick = renderer.pickTerrain(e.clientX - rect.left, e.clientY - rect.top);
    if (!pick) return;

    if (renderer.beginWhatIfPointer(pick.x, pick.z)) {
      activeToolPointerIdRef.current = e.pointerId;
      try {
        canvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic pointer events
      }
    }
  }, []);

  const handleCanvasPointerMove = useCallback((e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const renderer = rendererRef.current;
    if (!canvas || !renderer) return;
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;

    // Immediate path sampling when dragging a floodwall, sponge brush, or profile line
    if (activeToolPointerIdRef.current === e.pointerId) {
      const pick = renderer.pickTerrain(sx, sy);
      if (pick) {
        renderer.setHoverWorldPos([pick.x, pick.y, pick.z]);
        renderer.moveWhatIfPointer(pick.x, pick.z);
      }
      return;
    }

    pendingPickCoordsRef.current = { x: sx, y: sy };

    if (pickRafRef.current === null) {
      pickRafRef.current = requestAnimationFrame(() => {
        pickRafRef.current = null;
        const r = rendererRef.current;
        const coords = pendingPickCoordsRef.current;
        if (!r || !coords) return;

        const pick = r.pickTerrain(coords.x, coords.y);
        if (!pick) {
          r.setHoverWorldPos(null);
          setCursorInfo(null);
          return;
        }

        r.setHoverWorldPos([pick.x, pick.y, pick.z]);

        const gridSize = r.assets.dataset.manifest.gridSize;
        const cellIdx = pick.iz * gridSize + pick.ix;
        const { surfaceParams, bldgMask, bldgMeta } = r.assets.dataset;
        const landuseCode = surfaceParams[cellIdx * 4 + 3] ?? 0;
        const roofElev = bldgMask[cellIdx * 2] ?? 0;
        const bldgId = Math.round(bldgMask[cellIdx * 2 + 1] ?? 0);
        const building =
          bldgId >= 1 && bldgId <= bldgMeta.length ? (bldgMeta[bldgId - 1] ?? null) : null;

        setCursorInfo({ pick, landuseCode, building, roofElev });
      });
    }
  }, []);

  const handleCanvasPointerUp = useCallback((e: React.PointerEvent<HTMLCanvasElement>) => {
    if (activeToolPointerIdRef.current !== e.pointerId) return;
    activeToolPointerIdRef.current = null;
    rendererRef.current?.endWhatIfPointer();
    try {
      canvasRef.current?.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  }, []);

  const handleCanvasPointerLeave = useCallback(() => {
    pendingPickCoordsRef.current = null;
    if (activeToolPointerIdRef.current === null) {
      rendererRef.current?.setHoverWorldPos(null);
      setCursorInfo(null);
    }
  }, []);

  const canvasCursorClass =
    activeTool === 'none'
      ? 'cursor-grab active:cursor-grabbing'
      : 'cursor-crosshair';

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-slate-950 text-slate-100 select-none">
      {/* Top Industrial Command Header */}
      <TopHeader
        manifest={manifest}
        telemetry={telemetry}
        physicsMode={physicsMode}
        basemapMode={basemapMode}
        hasOrthoTexture={hasOrthoTexture}
        activePreset={activePreset}
        qualityTier={qualityTier}
        gpuProfile={gpuProfile}
        sunHour={sunHour}
        vramBytes={vramBytes}
        loadTimeMs={loadTimeMs}
        telemetryPanelOpen={telemetryPanelOpen}
        storyModeActive={storyState.active}
        onPhysicsModeChange={handlePhysicsModeChange}
        onBasemapChange={handleBasemapChange}
        onSelectPreset={handleSelectPreset}
        onQualityTierChange={handleQualityTierChange}
        onSunHourChange={handleSunHourChange}
        onToggleTelemetryPanel={handleToggleTelemetryPanel}
        onToggleStoryMode={handleToggleStoryMode}
      />

      {/* Fullscreen Native WebGPU 3D Viewport */}
      <main className="relative min-h-0 flex-1 overflow-hidden">
        <canvas
          ref={canvasRef}
          onPointerDown={handleCanvasPointerDown}
          onPointerMove={handleCanvasPointerMove}
          onPointerUp={handleCanvasPointerUp}
          onPointerCancel={handleCanvasPointerUp}
          onPointerLeave={handleCanvasPointerLeave}
          onWheel={() => {
            if (storyRef.current?.isActive()) storyRef.current.stop();
          }}
          className={`block h-full w-full ${canvasCursorClass}`}
        />

        {/* 3D Split-Screen Curtain Interactive Drag Divider */}
        {ready && !fatalError && physicsMode !== 'lbm' && (
          <SplitCurtainOverlay
            curtain={curtainState}
            onSplitXChange={handleCurtainSplitXChange}
            onModeChange={handleCurtainModeChange}
          />
        )}

        {/* Top-Center What-If Spatial Editing Toolbar */}
        {ready && !fatalError && (
          <WhatIfToolbar
            activeTool={activeTool}
            params={toolParams}
            summary={whatIfSummary}
            onSelectTool={handleSelectTool}
            onUpdateParams={handleUpdateToolParams}
            onUndo={handleUndoWhatIf}
            onClearAll={handleClearAllWhatIf}
          />
        )}

        {/* Coupled Mode Left Dual-Field Sub-Tab Switcher */}
        {ready && !fatalError && physicsMode === 'coupled' && (
          <div className="pointer-events-auto absolute top-3 left-3 z-20 flex w-[308px] items-center gap-1 rounded-xl border border-fuchsia-500/35 bg-slate-950/90 p-1 text-[11px] shadow-xl backdrop-blur-md">
            <button
              type="button"
              onClick={() => setCoupledTab('wind')}
              className={`flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg py-1 font-semibold transition ${
                coupledTab === 'wind'
                  ? 'border border-fuchsia-400/50 bg-fuchsia-500/20 text-fuchsia-100'
                  : 'text-slate-400 hover:bg-slate-800/80 hover:text-slate-200'
              }`}
            >
              <Wind className="h-3.5 w-3.5" />
              <span>风场 &amp; {(lbmConfig.particleCount / 1000).toFixed(0)}k 丝带</span>
            </button>
            <button
              type="button"
              onClick={() => setCoupledTab('swe')}
              className={`flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg py-1 font-semibold transition ${
                coupledTab === 'swe'
                  ? 'border border-sky-400/50 bg-sky-500/20 text-sky-100'
                  : 'text-slate-400 hover:bg-slate-800/80 hover:text-slate-200'
              }`}
            >
              <CloudRain className="h-3.5 w-3.5" />
              <span>暴雨内涝 SWE</span>
            </button>
          </div>
        )}

        {/* Left SWE Simulation Control Panel (SWE mode or Coupled->SWE tab) */}
        {ready && !fatalError && (physicsMode === 'swe' || (physicsMode === 'coupled' && coupledTab === 'swe')) && (
          <SimControlPanel
            manifest={manifest}
            config={sweConfig}
            telemetry={telemetry}
            topOffsetClass={physicsMode === 'coupled' ? 'top-14' : 'top-3'}
            particlesEnabled={lbmConfig.particlesEnabled}
            particleCount={lbmConfig.particleCount}
            coupledMode={physicsMode === 'coupled'}
            onToggleRunning={handleToggleRunning}
            onSpeedChange={handleSpeedChange}
            onSubstepsChange={handleSubstepsChange}
            onRainPresetChange={handleRainPresetChange}
            onCustomRainChange={handleCustomRainChange}
            onWaterModeChange={handleWaterModeChange}
            onToggleParticles={handleToggleParticles}
            onParticleCountChange={handleParticleCountChange}
            onReset={handleResetSwe}
          />
        )}

        {/* Left LBM Urban Wind Field & Particle Control Panel (LBM mode or Coupled->Wind tab) */}
        {ready && !fatalError && (physicsMode === 'lbm' || (physicsMode === 'coupled' && coupledTab === 'wind')) && (
          <WindControlPanel
            config={lbmConfig}
            telemetry={telemetry}
            coupledMode={physicsMode === 'coupled'}
            topOffsetClass={physicsMode === 'coupled' ? 'top-14' : 'top-3'}
            builtTowerCount={whatIfSummary.builtTowerCount}
            demolishedCount={whatIfSummary.demolishedCount}
            onToggleRunning={handleToggleLbmRunning}
            onSubstepsChange={handleLbmSubstepsChange}
            onWindSpeedChange={handleLbmWindSpeedChange}
            onWindDirectionChange={handleLbmWindDirectionChange}
            onSliceHeightChange={handleLbmSliceHeightChange}
            onVisualModeChange={handleLbmVisualModeChange}
            onSliceOpacityChange={handleLbmSliceOpacityChange}
            onToggleSliceEnabled={handleToggleWindSlice}
            onToggleParticles={handleToggleParticles}
            onParticleCountChange={handleParticleCountChange}
            onReset={handleResetLbm}
            onQuickPlaceTower={handleQuickPlace200mTower}
          />
        )}

        {/* Right Real-Time GPU Flood Risk Analytics, Baseline A/B & PLATEAU Truth Panel */}
        {ready && !fatalError && physicsMode !== 'lbm' && (
          <AnalyticsPanel
            stats={simStats}
            pois={poiStatuses}
            baseline={baseline}
            whatIfSummary={whatIfSummary}
            truthMetrics={truthMetrics}
            truthHeatmapEnabled={truthHeatmapEnabled}
            curtain={curtainState}
            onCaptureBaseline={handleCaptureBaseline}
            onRerunAgainstBaseline={handleRerunAgainstBaseline}
            onClearBaseline={handleClearBaseline}
            onToggleTruthHeatmap={handleToggleTruthHeatmap}
            onCurtainModeChange={handleCurtainModeChange}
            onCurtainSplitXChange={handleCurtainSplitXChange}
            onFlyToPoi={handleFlyToPoi}
          />
        )}

        {/* Startup Auto GPU Recognition & Tier Toast */}
        {ready && !fatalError && gpuBannerVisible && gpuProfile && !storyState.active && !profileData && (
          <div className="pointer-events-auto absolute bottom-4 left-1/2 z-30 flex max-w-[calc(100%-2rem)] -translate-x-1/2 items-center gap-2.5 rounded-xl border border-cyan-400/40 bg-slate-950/92 px-3.5 py-2 text-xs shadow-2xl shadow-black/70 backdrop-blur-md">
            <Cpu
              className={`h-4 w-4 shrink-0 ${
                gpuProfile.vendor === 'nvidia'
                  ? 'text-lime-400'
                  : gpuProfile.vendor === 'amd'
                    ? 'text-rose-400'
                    : 'text-cyan-400'
              }`}
            />
            <span className="text-slate-200">{gpuProfile.recommendationReason}</span>
            <button
              type="button"
              onClick={() => {
                setTelemetryPanelOpen(true);
                setGpuBannerVisible(false);
              }}
              className="shrink-0 cursor-pointer rounded-md border border-cyan-400/45 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
            >
              详情/校准
            </button>
            <button
              type="button"
              onClick={() => setGpuBannerVisible(false)}
              aria-label="关闭显卡识别提示"
              className="flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded text-slate-400 transition hover:bg-slate-800 hover:text-white"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* GPU Timestamp Telemetry Scientific Monitor Panel */}
        {ready && !fatalError && (
          <GpuTelemetryPanel
            open={telemetryPanelOpen}
            avoidBottomOverlap={storyState.active || profileData !== null}
            telemetry={telemetry}
            stats={simStats}
            physicsMode={physicsMode}
            qualityTier={qualityTier}
            vramBytes={vramBytes}
            adapterSummary={adapterSummary}
            gpuProfile={gpuProfile}
            onQualityTierChange={handleQualityTierChange}
            onOverrideVramGb={handleOverrideVramGb}
            onClose={() => setTelemetryPanelOpen(false)}
          />
        )}

        {/* 5-Act Story Mode Subtitle & Progress Overlay */}
        {ready && !fatalError && (
          <StoryModeOverlay
            state={storyState}
            onTogglePause={handleStoryTogglePause}
            onJumpAct={handleStoryJumpAct}
            onStop={handleStoryStop}
          />
        )}

        {/* Bottom-Center 20 Hz Dynamic Hydrological Profile Chart */}
        {ready && !fatalError && profileData && (
          <ProfileChart data={profileData} onClose={handleCloseProfile} />
        )}

        {/* Loading Overlay */}
        {!ready && !fatalError && (
          <div className="absolute inset-0 z-30 flex items-center justify-center bg-slate-950/95 backdrop-blur-sm">
            <div className="w-full max-w-md rounded-2xl border border-cyan-500/30 bg-slate-900/90 p-6 shadow-2xl shadow-cyan-950/40">
              <div className="flex items-center gap-3">
                <Loader2 className="h-5 w-5 animate-spin text-cyan-400" />
                <div>
                  <h2 className="text-sm font-semibold tracking-wide text-white">
                    Shibuya-4D 原生 WebGPU 引擎初始化
                  </h2>
                  <p className="mt-0.5 font-mono text-xs text-cyan-300/90">{loadProgress.stage}</p>
                </div>
              </div>
              <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-sky-400 transition-all duration-200"
                  style={{ width: `${Math.round(loadProgress.fraction * 100)}%` }}
                />
              </div>
              <div className="mt-3 flex justify-between font-mono text-[10px] text-slate-500">
                <span>GSI 5m DEM · PLATEAU 13113 LoD2 · OSM · GSI Ortho</span>
                <span>{Math.round(loadProgress.fraction * 100)}%</span>
              </div>
            </div>
          </div>
        )}

        {/* Graceful WebGPU Unsupported / Error Fallback */}
        {fatalError && (
          <div className="absolute inset-0 z-30 flex items-center justify-center bg-slate-950/95 p-6">
            <div className="w-full max-w-lg rounded-2xl border border-rose-500/40 bg-slate-900/95 p-6 shadow-2xl">
              <div className="flex items-start gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-rose-500/30 bg-rose-500/15">
                  <AlertTriangle className="h-5 w-5 text-rose-400" />
                </div>
                <div>
                  <h2 className="text-base font-bold text-white">{fatalError.title}</h2>
                  <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
                    {fatalError.detail}
                  </p>
                  <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950/70 p-3 font-mono text-xs text-slate-400">
                    推荐环境：Chrome 113+ / Edge 113+（开启硬件加速），Windows D3D12 / macOS Metal /
                    Linux Vulkan。
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Bottom Real-Time Geospatial Status Bar */}
      <BottomStatusBar
        cursorInfo={cursorInfo}
        triangleCount={meshCounts.triangles}
        vertexCount={meshCounts.vertices}
      />
    </div>
  );
}
