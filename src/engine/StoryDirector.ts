/**
 * Shibuya-4D WebGPU — 5-Act Automated Demo Director (Story Mode)
 *
 * Total runtime: ~2 min 40 sec (160 seconds), zero-error deterministic 5-act choreography:
 *   Act 1 (0..28s)   : 0.5m Ultra Shibuya 3D Base & 24h Real-Time CSM Soft Shadows / Night Glow
 *   Act 2 (28..64s)  : 100-Yr Storm 1.0m Sub-Street Runoff Down Dogenzaka Into Hachiko Valley
 *   Act 3 (64..100s) : Auto What-If Floodwall + Sponge + Pumps & 3D Curtain A Mitigation Wipe
 *   Act 4 (100..132s): 1024^2 LBM + 500k HDR Ribbon Wind Field & Coupled Typhoon+Flood Mode
 *   Act 5 (132..160s): PLATEAU 13113 Official Truth CSI/IoU/RMSE + Curtain B + Heatmap + Telemetry
 *
 * Supports instant interrupt/takeover via Escape, pointer interaction, pause, or jumping to any Act.
 */

import type {
  BasemapMode,
  BaselineSnapshot,
  PhysicsMode,
  StoryModeState,
} from '../types/sim';
import type { SceneRenderer } from './SceneRenderer';

export interface StoryActSpec {
  index: number;
  startSec: number;
  durationSec: number;
  badge: string;
  title: string;
  subtitle: string;
}

export const STORY_ACTS: readonly StoryActSpec[] = [
  {
    index: 0,
    startSec: 0,
    durationSec: 28,
    badge: '第 1 / 5 幕 · 实景底座与 24h 光影',
    title: '涩谷 0.5m 超清真三维底座与 24h CSM 级联软阴影',
    subtitle:
      '原生 WebGPU 离线加载 7,999 栋 PLATEAU LoD2 建筑与 4K (0.5m/px) 正射航空影像；拖动东京 24 小时太阳轨迹，实时演化 2048²×2 CSM 软阴影、PBR 玻璃反射与涩谷夜景窗格微光。',
  },
  {
    index: 1,
    startSec: 28,
    durationSec: 36,
    badge: '第 2 / 5 幕 · 2048² 百年暴雨内涝',
    title: '百年一遇暴雨 1.0m 亚街道级沿道玄坂高速汇流',
    subtitle:
      '启动 2048×2048 (419 万单元) GPU 局部惯性浅水求解器与芝加哥百年暴雨雨型，清晰呈现雨水顺道玄坂陡坡冲入八公口与涩谷站谷底，受淹楼栋自动触发 3D 橙红脉冲告警。',
  },
  {
    index: 2,
    startSec: 64,
    durationSec: 36,
    badge: '第 3 / 5 幕 · What-If 改造与 3D 卷帘减损',
    title: '自动筑防洪堤 + 海绵透水改造与 3D 卷帘对比',
    subtitle:
      '冻结改造前 Baseline 基准后，自动布设道玄坂 2.6m 防洪墙、海绵绿带与应急抽水泵站；左右扫动 3D 卷帘实时对比改造前（左）与改造后（右）的截流减损与受保护建筑数。',
  },
  {
    index: 3,
    startSec: 100,
    durationSec: 32,
    badge: '第 4 / 5 幕 · 50 万丝带风场与水风耦合',
    title: '1024² LBM+LES 城市风场 · 50 万 HDR 丝带与双场耦合',
    subtitle:
      '零拷贝切入 1024² D2Q9+Smagorinsky LES 城市风场与 50 万 6 节点 HDR 发光丝带粒子，透视摩天楼狭管加速与卡门涡街，并并发开启“台风+暴雨”水风双场耦合仿真。',
  },
  {
    index: 4,
    startSec: 132,
    durationSec: 28,
    badge: '第 5 / 5 幕 · 官方真值验真与 GPU 遥测',
    title: 'PLATEAU 13113 官方真值 CSI/IoU/RMSE 与 GPU Telemetry',
    subtitle:
      '2048² GPU 逐像素比对自研 SWE 与国土交通省 PLATEAU 官方浸水真值，实时输出 CSI(IoU)、POD、RMSE，叠加空间误差热力图与各渲染和计算阶段的 GPU 耗时。',
  },
] as const;

export const STORY_TOTAL_DURATION_SEC = STORY_ACTS.reduce((acc, a) => acc + a.durationSec, 0);

export interface StoryUiSyncCallbacks {
  onStateChange: (state: StoryModeState) => void;
  onBasemapSync: (mode: BasemapMode) => void;
  onSunHourSync: (hour: number) => void;
  onPhysicsModeSync: (mode: PhysicsMode) => void;
  onBaselineSync: (snap: BaselineSnapshot | null) => void;
  onTelemetryOpenSync: (open: boolean) => void;
  onTruthHeatmapSync: (enabled: boolean) => void;
}

export class StoryDirector {
  private readonly renderer: SceneRenderer;
  private readonly ui: StoryUiSyncCallbacks;

  private active = false;
  private paused = false;
  private elapsedSec = 0;
  private lastTickMs = 0;
  private rafId: number | null = null;
  private enteredActIndex = -1;

  // One-shot milestone flags inside acts
  private act1CameraPhase = 0;
  private act2CameraPhase = 0;
  private act3Phase = 0;
  private act4Phase = 0;
  private act5Phase = 0;

  constructor(renderer: SceneRenderer, ui: StoryUiSyncCallbacks) {
    this.renderer = renderer;
    this.ui = ui;
  }

  public isActive(): boolean {
    return this.active;
  }

  public isPaused(): boolean {
    return this.paused;
  }

  public getState(): StoryModeState {
    const act = this.findAct(this.elapsedSec);
    const localSec = Math.max(0, this.elapsedSec - act.startSec);
    return {
      active: this.active,
      paused: this.paused,
      actIndex: act.index,
      totalActs: STORY_ACTS.length,
      actTitle: act.title,
      subtitle: act.subtitle,
      badge: act.badge,
      elapsedSec: Math.min(this.elapsedSec, STORY_TOTAL_DURATION_SEC),
      totalDurationSec: STORY_TOTAL_DURATION_SEC,
      actProgress: Math.min(1, localSec / act.durationSec),
    };
  }

  private findAct(sec: number): StoryActSpec {
    for (let i = STORY_ACTS.length - 1; i >= 0; i--) {
      if (sec >= STORY_ACTS[i].startSec) return STORY_ACTS[i];
    }
    return STORY_ACTS[0];
  }

  public start(startActIndex = 0): void {
    const clampedIdx = Math.max(0, Math.min(STORY_ACTS.length - 1, startActIndex));
    this.active = true;
    this.paused = false;
    this.elapsedSec = STORY_ACTS[clampedIdx].startSec;
    this.enteredActIndex = -1;
    this.resetSubPhases();
    this.lastTickMs = performance.now();

    // Ensure clean tool state before automated presentation
    this.renderer.setWhatIfTool('none');
    this.renderer.setProfileSegment(null);

    this.enterActIfNeeded(clampedIdx);
    this.emitState();
    this.scheduleLoop();
  }

  public jumpToAct(actIndex: number): void {
    const clampedIdx = Math.max(0, Math.min(STORY_ACTS.length - 1, actIndex));
    if (!this.active) {
      this.start(clampedIdx);
      return;
    }
    this.elapsedSec = STORY_ACTS[clampedIdx].startSec;
    this.enteredActIndex = -1;
    this.resetSubPhases();
    this.lastTickMs = performance.now();
    this.enterActIfNeeded(clampedIdx);
    this.emitState();
  }

  public togglePause(): void {
    if (!this.active) return;
    this.paused = !this.paused;
    this.lastTickMs = performance.now();
    this.emitState();
  }

  public stop(): void {
    if (!this.active) return;
    this.active = false;
    this.paused = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.emitState();
  }

  private resetSubPhases(): void {
    this.act1CameraPhase = 0;
    this.act2CameraPhase = 0;
    this.act3Phase = 0;
    this.act4Phase = 0;
    this.act5Phase = 0;
  }

  private scheduleLoop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
    }
    const tick = (now: number) => {
      if (!this.active) {
        this.rafId = null;
        return;
      }
      const dtSec = Math.max(0.001, Math.min(0.1, (now - this.lastTickMs) * 0.001));
      this.lastTickMs = now;

      if (!this.paused) {
        this.elapsedSec += dtSec;
        if (this.elapsedSec >= STORY_TOTAL_DURATION_SEC) {
          this.elapsedSec = STORY_TOTAL_DURATION_SEC;
          this.emitState();
          this.stop();
          return;
        }
        const act = this.findAct(this.elapsedSec);
        this.enterActIfNeeded(act.index);
        this.updateAct(act.index, this.elapsedSec - act.startSec);
        this.emitState();
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private emitState(): void {
    this.ui.onStateChange(this.getState());
  }

  private setSun(hour: number): void {
    this.renderer.setSunHour(hour);
    this.ui.onSunHourSync(hour);
  }

  private setBasemap(mode: BasemapMode): void {
    this.renderer.setBasemapMode(mode);
    this.ui.onBasemapSync(mode);
  }

  private setPhysics(mode: PhysicsMode): void {
    this.renderer.setPhysicsMode(mode);
    this.ui.onPhysicsModeSync(mode);
  }

  private enterActIfNeeded(actIndex: number): void {
    if (this.enteredActIndex === actIndex) return;
    this.enteredActIndex = actIndex;
    this.resetSubPhases();

    const r = this.renderer;

    if (actIndex === 0) {
      // ACT 1: 0.5m Ultra Shibuya 3D Base + 24h CSM Soft Shadows + Night Glow
      this.ui.onTelemetryOpenSync(false);
      r.setCurtainMode('off');
      r.setTruthHeatmapEnabled(false);
      this.ui.onTruthHeatmapSync(false);
      r.clearAllWhatIf();
      r.clearBaselineSnapshot();
      this.ui.onBaselineSync(null);
      this.setPhysics('swe');
      r.resetSwe();
      r.setSweRunning(false);
      r.setParticlesEnabled(false);
      if (r.assets.hasOrthoTexture) {
        this.setBasemap('gsi_ortho');
      }
      this.setSun(8.5);
      r.flyToCustom([-40, 22, -90], 980, -0.55, 0.50, 2200);
    } else if (actIndex === 1) {
      // ACT 2: 100-Yr Storm 1.0m Sub-Street Runoff Down Dogenzaka
      this.ui.onTelemetryOpenSync(false);
      r.setCurtainMode('off');
      r.setTruthHeatmapEnabled(false);
      this.ui.onTruthHeatmapSync(false);
      r.clearAllWhatIf();
      this.setPhysics('swe');
      this.setBasemap('cyber_dark');
      this.setSun(15.2);
      const preset = r.gpu.getQualityPreset();
      r.setRainPreset('100yr');
      r.setSweSpeedMultiplier(20);
      r.setSweSubstepsPerFrame(preset.sweSubsteps);
      r.setWaterRenderMode('optical');
      r.resetSwe();
      r.setSweRunning(true);
      r.setParticleCount(preset.particleCount);
      r.setParticlesEnabled(true);
      r.flyToPreset('dogenzaka');
    } else if (actIndex === 2) {
      // ACT 3: Auto What-If Floodwall + Sponge + Pumps & Curtain Mode A
      this.ui.onTelemetryOpenSync(false);
      r.setTruthHeatmapEnabled(false);
      this.ui.onTruthHeatmapSync(false);
      this.setPhysics('swe');
      this.setBasemap('cyber_dark');
      this.setSun(15.4);
      r.setWaterRenderMode('optical');
      r.setParticlesEnabled(false);

      // Ensure storm has real flood depth if user jumped directly to Act 3
      const cfg = r.getSweConfig();
      if (cfg.simTimeSec < 120) {
        r.setRainPreset('100yr');
        r.setSweSpeedMultiplier(20);
        r.setSweRunning(true);
      }
      r.flyToCustom([-80, 18, -120], 480, -1.05, 0.56, 1800);
    } else if (actIndex === 3) {
      // ACT 4: 1024^2 LBM + 500k HDR Ribbon Wind Field -> Coupled Typhoon+Flood
      this.ui.onTelemetryOpenSync(false);
      r.setCurtainMode('off');
      r.setTruthHeatmapEnabled(false);
      this.ui.onTruthHeatmapSync(false);
      r.clearAllWhatIf();
      this.setBasemap('cyber_dark');
      this.setSun(17.6); // Golden twilight makes HDR Venturi ribbon Bloom pop!
      this.setPhysics('lbm');
      r.setLbmWindSpeedMs(24);
      r.setLbmWindDirectionDeg(235);
      r.setLbmSliceHeightM(12);
      r.setLbmVisualMode('speed');
      r.setWindSliceEnabled(true);
      const preset = r.gpu.getQualityPreset();
      r.setLbmRunning(true);
      r.setParticleCount(preset.particleCount);
      r.setParticlesEnabled(true);
      r.flyToCustom([-20, 28, -40], 680, -0.45, 0.46, 2000);
    } else if (actIndex === 4) {
      // ACT 5: PLATEAU Official Truth CSI/IoU/RMSE + Curtain Mode B + Error Heatmap + GPU Telemetry
      this.setPhysics('swe');
      this.setBasemap('cyber_dark');
      this.setSun(15.0);
      r.setParticlesEnabled(false);
      r.setWaterRenderMode('depth_ramp');
      r.setRainPreset('extreme_2023');
      r.setSweSpeedMultiplier(20);
      r.setSweRunning(true);
      r.setTruthValidationEnabled(true);
      r.setCurtainMode('swe_vs_truth');
      r.setCurtainSplitX(0.5);
      this.ui.onTelemetryOpenSync(true);
      r.flyToCustom([15, 18, -30], 1120, -0.22, 0.88, 2000);
    }
  }

  private updateAct(actIndex: number, localSec: number): void {
    const r = this.renderer;

    if (actIndex === 0) {
      // Sweep 24h Tokyo sun smoothly: 08:30 -> 17:30 -> 21:15 -> 15:15
      if (localSec < 12) {
        const t = localSec / 12;
        this.setSun(8.5 + t * 9.0); // 08:30 -> 17:30 golden sunset
      } else if (localSec < 20) {
        const t = (localSec - 12) / 8;
        this.setSun(17.5 + t * 3.8); // 17:30 -> 21:18 night glow
      } else {
        const t = (localSec - 20) / 8;
        this.setSun(21.3 - t * 6.1); // back to crisp afternoon 15:12
      }

      if (localSec > 8 && this.act1CameraPhase === 0) {
        this.act1CameraPhase = 1;
        r.flyToCustom([-95, 18, -155], 340, 2.55, 0.44, 3400);
      } else if (localSec > 18 && this.act1CameraPhase === 1) {
        this.act1CameraPhase = 2;
        r.flyToCustom([20, 22, -20], 1240, -0.25, 0.56, 3200);
      }
    } else if (actIndex === 1) {
      // Glide down Dogenzaka into Hachiko Crossing and Shibuya River valley floor
      if (localSec > 11 && this.act2CameraPhase === 0) {
        this.act2CameraPhase = 1;
        r.flyToPreset('hachiko');
      } else if (localSec > 23 && this.act2CameraPhase === 1) {
        this.act2CameraPhase = 2;
        r.flyToCustom([85, 16, 85], 450, 0.42, 0.48, 3000);
      }
    } else if (actIndex === 2) {
      // Phase 0 -> 1 (at 3s): Freeze Baseline + Deploy Floodwall/Sponge/Pumps + Rerun storm
      if (localSec >= 3.0 && this.act3Phase === 0) {
        this.act3Phase = 1;
        const snap = r.captureBaselineSnapshot();
        this.ui.onBaselineSync(snap);
        r.applyStoryMitigationPackage();
        r.rerunAgainstBaseline();
        r.setSweSpeedMultiplier(20);
        r.flyToCustom([-110, 18, -150], 410, -0.78, 0.58, 2200);
      }
      // Phase 1 -> 2 (at 13s): Engage 3D Split-Screen Curtain Mode A (Baseline vs What-If)
      if (localSec >= 13.0 && this.act3Phase === 1) {
        this.act3Phase = 2;
        r.setCurtainMode('baseline_vs_whatif');
        r.setCurtainSplitX(0.22);
      }
      // Smoothly animate Curtain A back and forth so judges see floodwalls & reduction live
      if (this.act3Phase >= 2) {
        const sweepT = localSec - 13.0;
        const splitX = 0.5 + 0.30 * Math.sin(sweepT * 0.48 - 1.1);
        r.setCurtainSplitX(splitX);
      }
    } else if (actIndex === 3) {
      // Sweep LBM height slice smoothly 12m -> 55m -> 15m, then switch to Coupled Typhoon+Flood!
      if (localSec < 14) {
        const h = 12 + Math.sin((localSec / 14) * Math.PI) * 44;
        r.setLbmSliceHeightM(Math.round(h));
      } else if (this.act4Phase === 0) {
        this.act4Phase = 1;
        r.setLbmSliceHeightM(14);
        this.setPhysics('coupled');
        r.setSweRunning(true);
        r.setLbmRunning(true);
        r.setParticlesEnabled(true);
        r.flyToCustom([-65, 22, -100], 540, -0.82, 0.44, 2600);
      }
    } else if (actIndex === 4) {
      // First 14s: Sweep 3D Split-Screen Curtain Mode B (Self-Developed SWE vs PLATEAU Official Truth)
      if (localSec < 14) {
        const splitX = 0.5 + 0.30 * Math.sin(localSec * 0.55 - 0.8);
        r.setCurtainSplitX(splitX);
      } else if (this.act5Phase === 0) {
        // Last 14s: Switch to full-screen Spatial Agreement Error Heatmap (Green=TP, Red=FN, Orange=FP)
        this.act5Phase = 1;
        r.setCurtainMode('off');
        r.setTruthHeatmapEnabled(true);
        this.ui.onTruthHeatmapSync(true);
        r.flyToCustom([0, 18, -20], 1320, -0.35, 0.92, 2400);
      }
    }
  }

  public destroy(): void {
    this.stop();
  }
}
