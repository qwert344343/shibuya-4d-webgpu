/**
 * Shibuya-4D WebGPU — Automatic NVIDIA / AMD GPU Profiler & Adaptive Tier Engine
 *
 * Identifies GPU vendor (NVIDIA / AMD / Intel / Apple / Software), exact model name,
 * architecture, form factor (Desktop / Laptop / Integrated), and VRAM capacity by
 * fusing WebGPU GPUAdapterInfo + GPUAdapter.limits + guarded WebGL debug renderer info.
 *
 * Automatically computes the optimal quality tier:
 *   - extreme  : Flagship >=12GB NVIDIA/AMD GPUs (4xMSAA + GTAO + Bloom + 2048^2 CSM + 1M particles + DPR 2.0)
 *   - ultra    : High-end >=8GB NVIDIA/AMD GPUs  (4xMSAA + GTAO + Bloom + 2048^2 CSM + 500k particles + DPR 1.5)
 *   - balanced : Mainstream 6-8GB GPUs           (1x HDR + Bloom + ACES + 1024^2 CSM + 250k particles + DPR 1.25)
 *   - eco      : <=4GB GPUs / iGPUs / Fallback   (1x HDR + ACES only + No CSM + 100k particles + DPR 1.0)
 */

import type {
  GpuFormFactor,
  GpuHardwareProfile,
  GpuVendor,
  QualityPresetSpec,
  RenderQualityTier,
  VramDetectionSource,
} from '../types/sim';

// ============================================================================
// 1. 4-Tier Hardware-Adaptive Quality Preset Table
// ============================================================================

export const QUALITY_TIER_ORDER: readonly RenderQualityTier[] = [
  'eco',
  'balanced',
  'ultra',
  'extreme',
] as const;

export const QUALITY_PRESETS: Record<RenderQualityTier, QualityPresetSpec> = {
  eco: {
    tier: 'eco',
    label: '轻量 Eco',
    shortLabel: 'Eco',
    badge: '≤4GB / 核显兼容',
    description: '关闭 4×MSAA、GTAO、Bloom 与 CSM 阴影，释放 180MB+ 显存，100k 粒子保障核显/4GB 流畅',
    minVramGb: 2,
    sampleCount: 1,
    enableGtao: false,
    enableBloom: false,
    csmEnabled: false,
    csmSize: 1024,
    maxDpr: 1.0,
    particleCount: 100000,
    sweSubsteps: 4,
    sweCoupledSubsteps: 3,
    lbmSubsteps: 3,
    lbmCoupledSubsteps: 2,
  },
  balanced: {
    tier: 'balanced',
    label: '均衡 Balanced',
    shortLabel: 'Balanced',
    badge: '6–8GB 主流独显',
    description: '1× HDR + Bloom + ACES + 1024²×2 CSM 软阴影 + 250k 丝带粒子，高帧率与观感兼得',
    minVramGb: 6,
    sampleCount: 1,
    enableGtao: false,
    enableBloom: true,
    csmEnabled: true,
    csmSize: 1024,
    maxDpr: 1.25,
    particleCount: 250000,
    sweSubsteps: 6,
    sweCoupledSubsteps: 4,
    lbmSubsteps: 4,
    lbmCoupledSubsteps: 3,
  },
  ultra: {
    tier: 'ultra',
    label: '超清 Ultra',
    shortLabel: 'Ultra',
    badge: '8–12GB 高端独显',
    description: 'HDR + 4×MSAA + GTAO + Bloom + ACES + 2048²×2 CSM + 500k 丝带粒子，全特效高帧运行',
    minVramGb: 8,
    sampleCount: 4,
    enableGtao: true,
    enableBloom: true,
    csmEnabled: true,
    csmSize: 2048,
    maxDpr: 1.5,
    particleCount: 500000,
    sweSubsteps: 8,
    sweCoupledSubsteps: 6,
    lbmSubsteps: 6,
    lbmCoupledSubsteps: 4,
  },
  extreme: {
    tier: 'extreme',
    label: '极限 Extreme',
    shortLabel: 'Extreme',
    badge: '≥12GB 旗舰独显',
    description: '原生 2×DPR + 4×MSAA + GTAO + Bloom + 2048²×2 CSM + 100万极限丝带粒子与高步频求解',
    minVramGb: 12,
    sampleCount: 4,
    enableGtao: true,
    enableBloom: true,
    csmEnabled: true,
    csmSize: 2048,
    maxDpr: 2.0,
    particleCount: 1000000,
    sweSubsteps: 10,
    sweCoupledSubsteps: 8,
    lbmSubsteps: 8,
    lbmCoupledSubsteps: 6,
  },
};

export function getQualityPreset(tier: RenderQualityTier): QualityPresetSpec {
  return QUALITY_PRESETS[tier];
}

// ============================================================================
// 2. GPU Model Knowledge Base (NVIDIA GeForce / Workstation & AMD Radeon)
//    Entries are ordered from MOST SPECIFIC to LEAST SPECIFIC within each family.
// ============================================================================

interface GpuModelEntry {
  vendor: GpuVendor;
  pattern: RegExp;
  modelName: string;
  series: string;
  archLabel: string;
  vramGb: number;
  vramVariantsGb?: readonly number[];
  computeScore: number; // 0..100
  laptopVramGb?: number;
  laptopVramVariantsGb?: readonly number[];
  laptopComputeScore?: number;
  formFactorOverride?: GpuFormFactor;
}

const GPU_MODEL_DATABASE: readonly GpuModelEntry[] = [
  // --------------------------------------------------------------------------
  // NVIDIA GeForce RTX 50 Series (Blackwell)
  // --------------------------------------------------------------------------
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5090\s*d\b/i,
    modelName: 'NVIDIA GeForce RTX 5090 D',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 32,
    computeScore: 100,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5090\b/i,
    modelName: 'NVIDIA GeForce RTX 5090',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 32,
    computeScore: 100,
    laptopVramGb: 24,
    laptopComputeScore: 94,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5080\b/i,
    modelName: 'NVIDIA GeForce RTX 5080',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 16,
    computeScore: 96,
    laptopVramGb: 16,
    laptopComputeScore: 86,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5070\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 5070 Ti',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 16,
    computeScore: 90,
    laptopVramGb: 12,
    laptopComputeScore: 78,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5070\b/i,
    modelName: 'NVIDIA GeForce RTX 5070',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 12,
    computeScore: 82,
    laptopVramGb: 8,
    laptopComputeScore: 68,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5060\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 5060 Ti',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 16,
    vramVariantsGb: [8, 16],
    computeScore: 72,
    laptopVramGb: 8,
    laptopComputeScore: 62,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5060\b/i,
    modelName: 'NVIDIA GeForce RTX 5060',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 8,
    computeScore: 64,
    laptopVramGb: 8,
    laptopComputeScore: 56,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5050\b/i,
    modelName: 'NVIDIA GeForce RTX 5050',
    series: 'GeForce RTX 50',
    archLabel: 'Blackwell',
    vramGb: 8,
    computeScore: 48,
    laptopVramGb: 8,
    laptopComputeScore: 44,
  },

  // --------------------------------------------------------------------------
  // NVIDIA GeForce RTX 40 Series (Ada Lovelace)
  // --------------------------------------------------------------------------
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4090\s*d\b/i,
    modelName: 'NVIDIA GeForce RTX 4090 D',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 24,
    computeScore: 98,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4090\b/i,
    modelName: 'NVIDIA GeForce RTX 4090',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 24,
    computeScore: 99,
    laptopVramGb: 16,
    laptopComputeScore: 88,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4080\s*super\b/i,
    modelName: 'NVIDIA GeForce RTX 4080 SUPER',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 16,
    computeScore: 93,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4080\b/i,
    modelName: 'NVIDIA GeForce RTX 4080',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 16,
    computeScore: 91,
    laptopVramGb: 12,
    laptopComputeScore: 80,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4070\s*ti\s*super\b/i,
    modelName: 'NVIDIA GeForce RTX 4070 Ti SUPER',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 16,
    computeScore: 87,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4070\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 4070 Ti',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 12,
    computeScore: 84,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4070\s*super\b/i,
    modelName: 'NVIDIA GeForce RTX 4070 SUPER',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 12,
    computeScore: 80,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4070\b/i,
    modelName: 'NVIDIA GeForce RTX 4070',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 12,
    computeScore: 76,
    laptopVramGb: 8,
    laptopComputeScore: 64,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4060\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 4060 Ti',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 8,
    vramVariantsGb: [8, 16],
    computeScore: 66,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4060\b/i,
    modelName: 'NVIDIA GeForce RTX 4060',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 8,
    computeScore: 56,
    laptopVramGb: 8,
    laptopComputeScore: 52,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4050\b/i,
    modelName: 'NVIDIA GeForce RTX 4050',
    series: 'GeForce RTX 40',
    archLabel: 'Ada Lovelace',
    vramGb: 6,
    computeScore: 44,
    laptopVramGb: 6,
    laptopComputeScore: 42,
  },

  // --------------------------------------------------------------------------
  // NVIDIA GeForce RTX 30 Series (Ampere)
  // --------------------------------------------------------------------------
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3090\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 3090 Ti',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 24,
    computeScore: 88,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3090\b/i,
    modelName: 'NVIDIA GeForce RTX 3090',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 24,
    computeScore: 85,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3080\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 3080 Ti',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 12,
    computeScore: 84,
    laptopVramGb: 16,
    laptopComputeScore: 76,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3080\b/i,
    modelName: 'NVIDIA GeForce RTX 3080',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 10,
    vramVariantsGb: [10, 12],
    computeScore: 80,
    laptopVramGb: 16,
    laptopVramVariantsGb: [8, 16],
    laptopComputeScore: 74,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3070\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 3070 Ti',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 8,
    computeScore: 71,
    laptopVramGb: 8,
    laptopComputeScore: 63,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3070\b/i,
    modelName: 'NVIDIA GeForce RTX 3070',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 8,
    computeScore: 68,
    laptopVramGb: 8,
    laptopComputeScore: 58,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3060\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 3060 Ti',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 8,
    computeScore: 62,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3060\b/i,
    modelName: 'NVIDIA GeForce RTX 3060',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 12,
    vramVariantsGb: [8, 12],
    computeScore: 54,
    laptopVramGb: 6,
    laptopComputeScore: 48,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3050\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 3050 Ti',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 4,
    computeScore: 34,
    laptopVramGb: 4,
    laptopComputeScore: 32,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*3050\b/i,
    modelName: 'NVIDIA GeForce RTX 3050',
    series: 'GeForce RTX 30',
    archLabel: 'Ampere',
    vramGb: 8,
    vramVariantsGb: [4, 6, 8],
    computeScore: 36,
    laptopVramGb: 4,
    laptopVramVariantsGb: [4, 6],
    laptopComputeScore: 30,
  },

  // --------------------------------------------------------------------------
  // NVIDIA GeForce RTX 20 & GTX 16 / 10 / 900 Series
  // --------------------------------------------------------------------------
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2080\s*ti\b/i,
    modelName: 'NVIDIA GeForce RTX 2080 Ti',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 11,
    computeScore: 70,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2080\s*super\b/i,
    modelName: 'NVIDIA GeForce RTX 2080 SUPER',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 8,
    computeScore: 63,
    laptopVramGb: 8,
    laptopComputeScore: 55,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2080\b/i,
    modelName: 'NVIDIA GeForce RTX 2080',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 8,
    computeScore: 60,
    laptopVramGb: 8,
    laptopComputeScore: 52,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2070\s*super\b/i,
    modelName: 'NVIDIA GeForce RTX 2070 SUPER',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 8,
    computeScore: 57,
    laptopVramGb: 8,
    laptopComputeScore: 49,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2070\b/i,
    modelName: 'NVIDIA GeForce RTX 2070',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 8,
    computeScore: 51,
    laptopVramGb: 8,
    laptopComputeScore: 45,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2060\s*super\b/i,
    modelName: 'NVIDIA GeForce RTX 2060 SUPER',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 8,
    computeScore: 49,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2060\b/i,
    modelName: 'NVIDIA GeForce RTX 2060',
    series: 'GeForce RTX 20',
    archLabel: 'Turing',
    vramGb: 6,
    vramVariantsGb: [6, 12],
    computeScore: 44,
    laptopVramGb: 6,
    laptopComputeScore: 40,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*2050\b/i,
    modelName: 'NVIDIA GeForce RTX 2050',
    series: 'GeForce RTX 20',
    archLabel: 'Ampere',
    vramGb: 4,
    computeScore: 28,
    laptopVramGb: 4,
    laptopComputeScore: 26,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1660\s*(ti|super)\b/i,
    modelName: 'NVIDIA GeForce GTX 1660 Ti/SUPER',
    series: 'GeForce GTX 16',
    archLabel: 'Turing',
    vramGb: 6,
    computeScore: 40,
    laptopVramGb: 6,
    laptopComputeScore: 36,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1660\b/i,
    modelName: 'NVIDIA GeForce GTX 1660',
    series: 'GeForce GTX 16',
    archLabel: 'Turing',
    vramGb: 6,
    computeScore: 36,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1650\s*(ti|super)\b/i,
    modelName: 'NVIDIA GeForce GTX 1650 Ti/SUPER',
    series: 'GeForce GTX 16',
    archLabel: 'Turing',
    vramGb: 4,
    computeScore: 29,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1650\b/i,
    modelName: 'NVIDIA GeForce GTX 1650',
    series: 'GeForce GTX 16',
    archLabel: 'Turing',
    vramGb: 4,
    computeScore: 25,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1080\s*ti\b/i,
    modelName: 'NVIDIA GeForce GTX 1080 Ti',
    series: 'GeForce GTX 10',
    archLabel: 'Pascal',
    vramGb: 11,
    computeScore: 56,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1080\b/i,
    modelName: 'NVIDIA GeForce GTX 1080',
    series: 'GeForce GTX 10',
    archLabel: 'Pascal',
    vramGb: 8,
    computeScore: 48,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1070\s*ti\b/i,
    modelName: 'NVIDIA GeForce GTX 1070 Ti',
    series: 'GeForce GTX 10',
    archLabel: 'Pascal',
    vramGb: 8,
    computeScore: 45,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1070\b/i,
    modelName: 'NVIDIA GeForce GTX 1070',
    series: 'GeForce GTX 10',
    archLabel: 'Pascal',
    vramGb: 8,
    computeScore: 41,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1060\b/i,
    modelName: 'NVIDIA GeForce GTX 1060',
    series: 'GeForce GTX 10',
    archLabel: 'Pascal',
    vramGb: 6,
    vramVariantsGb: [3, 6],
    computeScore: 32,
  },
  {
    vendor: 'nvidia',
    pattern: /gtx\s*1050(\s*ti)?\b/i,
    modelName: 'NVIDIA GeForce GTX 1050',
    series: 'GeForce GTX 10',
    archLabel: 'Pascal',
    vramGb: 4,
    computeScore: 22,
  },
  {
    vendor: 'nvidia',
    pattern: /geforce\s*mx\s*\d{3}/i,
    modelName: 'NVIDIA GeForce MX',
    series: 'GeForce MX',
    archLabel: 'Pascal / Turing',
    vramGb: 2,
    vramVariantsGb: [2, 4],
    computeScore: 16,
    formFactorOverride: 'laptop',
  },

  // --------------------------------------------------------------------------
  // NVIDIA Workstation (RTX Ada / RTX A-Series / TITAN / Quadro)
  // --------------------------------------------------------------------------
  {
    vendor: 'nvidia',
    pattern: /rtx\s*6000\s*ada\b/i,
    modelName: 'NVIDIA RTX 6000 Ada Generation',
    series: 'RTX Workstation',
    archLabel: 'Ada Lovelace',
    vramGb: 48,
    computeScore: 98,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*5000\s*ada\b/i,
    modelName: 'NVIDIA RTX 5000 Ada Generation',
    series: 'RTX Workstation',
    archLabel: 'Ada Lovelace',
    vramGb: 32,
    computeScore: 92,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4500\s*ada\b/i,
    modelName: 'NVIDIA RTX 4500 Ada Generation',
    series: 'RTX Workstation',
    archLabel: 'Ada Lovelace',
    vramGb: 24,
    computeScore: 84,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*4000\s*ada\b/i,
    modelName: 'NVIDIA RTX 4000 Ada Generation',
    series: 'RTX Workstation',
    archLabel: 'Ada Lovelace',
    vramGb: 20,
    computeScore: 78,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*a6000\b/i,
    modelName: 'NVIDIA RTX A6000',
    series: 'RTX Workstation',
    archLabel: 'Ampere',
    vramGb: 48,
    computeScore: 87,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*a5000\b/i,
    modelName: 'NVIDIA RTX A5000',
    series: 'RTX Workstation',
    archLabel: 'Ampere',
    vramGb: 24,
    computeScore: 80,
    laptopVramGb: 16,
    laptopComputeScore: 72,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*a4500\b/i,
    modelName: 'NVIDIA RTX A4500',
    series: 'RTX Workstation',
    archLabel: 'Ampere',
    vramGb: 20,
    computeScore: 76,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*a4000\b/i,
    modelName: 'NVIDIA RTX A4000',
    series: 'RTX Workstation',
    archLabel: 'Ampere',
    vramGb: 16,
    computeScore: 68,
    laptopVramGb: 8,
    laptopComputeScore: 60,
  },
  {
    vendor: 'nvidia',
    pattern: /rtx\s*a2000\b/i,
    modelName: 'NVIDIA RTX A2000',
    series: 'RTX Workstation',
    archLabel: 'Ampere',
    vramGb: 6,
    vramVariantsGb: [4, 6, 8, 12],
    computeScore: 44,
  },
  {
    vendor: 'nvidia',
    pattern: /titan\s*rtx\b/i,
    modelName: 'NVIDIA TITAN RTX',
    series: 'TITAN',
    archLabel: 'Turing',
    vramGb: 24,
    computeScore: 74,
  },

  // --------------------------------------------------------------------------
  // AMD Radeon RX 9000 Series (RDNA 4)
  // --------------------------------------------------------------------------
  {
    vendor: 'amd',
    pattern: /rx\s*9070\s*xt\b/i,
    modelName: 'AMD Radeon RX 9070 XT',
    series: 'Radeon RX 9000',
    archLabel: 'RDNA 4',
    vramGb: 16,
    computeScore: 89,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*9070\b/i,
    modelName: 'AMD Radeon RX 9070',
    series: 'Radeon RX 9000',
    archLabel: 'RDNA 4',
    vramGb: 16,
    computeScore: 83,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*9060\s*xt\b/i,
    modelName: 'AMD Radeon RX 9060 XT',
    series: 'Radeon RX 9000',
    archLabel: 'RDNA 4',
    vramGb: 16,
    vramVariantsGb: [8, 16],
    computeScore: 70,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*9060\b/i,
    modelName: 'AMD Radeon RX 9060',
    series: 'Radeon RX 9000',
    archLabel: 'RDNA 4',
    vramGb: 8,
    computeScore: 60,
  },

  // --------------------------------------------------------------------------
  // AMD Radeon RX 7000 Series (RDNA 3)
  // --------------------------------------------------------------------------
  {
    vendor: 'amd',
    pattern: /rx\s*7900\s*xtx\b/i,
    modelName: 'AMD Radeon RX 7900 XTX',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 24,
    computeScore: 92,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7900\s*xt\b/i,
    modelName: 'AMD Radeon RX 7900 XT',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 20,
    computeScore: 86,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7900\s*gre\b/i,
    modelName: 'AMD Radeon RX 7900 GRE',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 16,
    computeScore: 81,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7900\s*m\b/i,
    modelName: 'AMD Radeon RX 7900M',
    series: 'Radeon RX 7000M',
    archLabel: 'RDNA 3',
    vramGb: 16,
    computeScore: 78,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7800\s*xt\b/i,
    modelName: 'AMD Radeon RX 7800 XT',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 16,
    computeScore: 78,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7700\s*xt\b/i,
    modelName: 'AMD Radeon RX 7700 XT',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 12,
    computeScore: 71,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7700\s*s\b/i,
    modelName: 'AMD Radeon RX 7700S',
    series: 'Radeon RX 7000S',
    archLabel: 'RDNA 3',
    vramGb: 8,
    computeScore: 58,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7600\s*m\s*xt\b/i,
    modelName: 'AMD Radeon RX 7600M XT',
    series: 'Radeon RX 7000M',
    archLabel: 'RDNA 3',
    vramGb: 8,
    computeScore: 55,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7600\s*[ms]\b/i,
    modelName: 'AMD Radeon RX 7600M/S',
    series: 'Radeon RX 7000M',
    archLabel: 'RDNA 3',
    vramGb: 8,
    computeScore: 48,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7600\s*xt\b/i,
    modelName: 'AMD Radeon RX 7600 XT',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 16,
    computeScore: 59,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*7600\b/i,
    modelName: 'AMD Radeon RX 7600',
    series: 'Radeon RX 7000',
    archLabel: 'RDNA 3',
    vramGb: 8,
    computeScore: 54,
  },

  // --------------------------------------------------------------------------
  // AMD Radeon RX 6000 Series (RDNA 2)
  // --------------------------------------------------------------------------
  {
    vendor: 'amd',
    pattern: /rx\s*6950\s*xt\b/i,
    modelName: 'AMD Radeon RX 6950 XT',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 16,
    computeScore: 84,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6900\s*xt\b/i,
    modelName: 'AMD Radeon RX 6900 XT',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 16,
    computeScore: 81,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6850\s*m\s*xt\b/i,
    modelName: 'AMD Radeon RX 6850M XT',
    series: 'Radeon RX 6000M',
    archLabel: 'RDNA 2',
    vramGb: 12,
    computeScore: 70,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6800\s*xt\b/i,
    modelName: 'AMD Radeon RX 6800 XT',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 16,
    computeScore: 78,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6800\s*m\b/i,
    modelName: 'AMD Radeon RX 6800M',
    series: 'Radeon RX 6000M',
    archLabel: 'RDNA 2',
    vramGb: 12,
    computeScore: 66,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6800\s*s\b/i,
    modelName: 'AMD Radeon RX 6800S',
    series: 'Radeon RX 6000S',
    archLabel: 'RDNA 2',
    vramGb: 8,
    computeScore: 56,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6800\b/i,
    modelName: 'AMD Radeon RX 6800',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 16,
    computeScore: 73,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6750\s*(xt|gre)\b/i,
    modelName: 'AMD Radeon RX 6750 XT/GRE',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 12,
    vramVariantsGb: [10, 12],
    computeScore: 66,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6700\s*xt\b/i,
    modelName: 'AMD Radeon RX 6700 XT',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 12,
    computeScore: 64,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6700\s*[ms]\b/i,
    modelName: 'AMD Radeon RX 6700M/S',
    series: 'Radeon RX 6000M',
    archLabel: 'RDNA 2',
    vramGb: 10,
    vramVariantsGb: [8, 10],
    computeScore: 55,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6700\b/i,
    modelName: 'AMD Radeon RX 6700',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 10,
    computeScore: 58,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6650\s*xt\b/i,
    modelName: 'AMD Radeon RX 6650 XT',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 8,
    computeScore: 54,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6600\s*xt\b/i,
    modelName: 'AMD Radeon RX 6600 XT',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 8,
    computeScore: 51,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6600\s*[ms]\b/i,
    modelName: 'AMD Radeon RX 6600M/S',
    series: 'Radeon RX 6000M',
    archLabel: 'RDNA 2',
    vramGb: 8,
    computeScore: 44,
    formFactorOverride: 'laptop',
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6600\b/i,
    modelName: 'AMD Radeon RX 6600',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 8,
    computeScore: 46,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6500\s*(xt|m)\b/i,
    modelName: 'AMD Radeon RX 6500 XT/M',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 4,
    vramVariantsGb: [4, 8],
    computeScore: 28,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*6400\b/i,
    modelName: 'AMD Radeon RX 6400',
    series: 'Radeon RX 6000',
    archLabel: 'RDNA 2',
    vramGb: 4,
    computeScore: 23,
  },

  // --------------------------------------------------------------------------
  // AMD Radeon RX 5000 / Vega / RX 500 / Radeon PRO / APU Integrated
  // --------------------------------------------------------------------------
  {
    vendor: 'amd',
    pattern: /rx\s*5700\s*xt\b/i,
    modelName: 'AMD Radeon RX 5700 XT',
    series: 'Radeon RX 5000',
    archLabel: 'RDNA 1',
    vramGb: 8,
    computeScore: 50,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*5700\b/i,
    modelName: 'AMD Radeon RX 5700',
    series: 'Radeon RX 5000',
    archLabel: 'RDNA 1',
    vramGb: 8,
    computeScore: 46,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*5600\s*(xt|m)\b/i,
    modelName: 'AMD Radeon RX 5600 XT/M',
    series: 'Radeon RX 5000',
    archLabel: 'RDNA 1',
    vramGb: 6,
    computeScore: 42,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*5500\s*(xt|m)\b/i,
    modelName: 'AMD Radeon RX 5500 XT/M',
    series: 'Radeon RX 5000',
    archLabel: 'RDNA 1',
    vramGb: 8,
    vramVariantsGb: [4, 8],
    computeScore: 34,
  },
  {
    vendor: 'amd',
    pattern: /radeon\s*pro\s*w7900\b/i,
    modelName: 'AMD Radeon PRO W7900',
    series: 'Radeon PRO',
    archLabel: 'RDNA 3',
    vramGb: 48,
    computeScore: 90,
  },
  {
    vendor: 'amd',
    pattern: /radeon\s*pro\s*w7800\b/i,
    modelName: 'AMD Radeon PRO W7800',
    series: 'Radeon PRO',
    archLabel: 'RDNA 3',
    vramGb: 32,
    computeScore: 84,
  },
  {
    vendor: 'amd',
    pattern: /radeon\s*pro\s*w7700\b/i,
    modelName: 'AMD Radeon PRO W7700',
    series: 'Radeon PRO',
    archLabel: 'RDNA 3',
    vramGb: 16,
    computeScore: 74,
  },
  {
    vendor: 'amd',
    pattern: /radeon\s*pro\s*w6800\b/i,
    modelName: 'AMD Radeon PRO W6800',
    series: 'Radeon PRO',
    archLabel: 'RDNA 2',
    vramGb: 32,
    computeScore: 74,
  },
  {
    vendor: 'amd',
    pattern: /radeon\s*vii\b/i,
    modelName: 'AMD Radeon VII',
    series: 'Radeon Vega',
    archLabel: 'Vega 20',
    vramGb: 16,
    computeScore: 54,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*vega\s*64\b/i,
    modelName: 'AMD Radeon RX Vega 64',
    series: 'Radeon Vega',
    archLabel: 'GCN 5 / Vega',
    vramGb: 8,
    computeScore: 44,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*vega\s*56\b/i,
    modelName: 'AMD Radeon RX Vega 56',
    series: 'Radeon Vega',
    archLabel: 'GCN 5 / Vega',
    vramGb: 8,
    computeScore: 40,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*(590|580)\b/i,
    modelName: 'AMD Radeon RX 580/590',
    series: 'Radeon RX 500',
    archLabel: 'Polaris (GCN 4)',
    vramGb: 8,
    vramVariantsGb: [4, 8],
    computeScore: 34,
  },
  {
    vendor: 'amd',
    pattern: /rx\s*(570|480|470)\b/i,
    modelName: 'AMD Radeon RX 470/480/570',
    series: 'Radeon RX 400/500',
    archLabel: 'Polaris (GCN 4)',
    vramGb: 4,
    vramVariantsGb: [4, 8],
    computeScore: 28,
  },
  {
    vendor: 'amd',
    pattern: /radeon(?:\(tm\))?\s*8060\s*s\b/i,
    modelName: 'AMD Radeon 8060S Graphics',
    series: 'Radeon Strix Halo',
    archLabel: 'RDNA 3.5',
    vramGb: 16,
    computeScore: 62,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'amd',
    pattern: /radeon(?:\(tm\))?\s*890\s*m\b/i,
    modelName: 'AMD Radeon 890M Graphics',
    series: 'Radeon APU',
    archLabel: 'RDNA 3.5',
    vramGb: 6,
    computeScore: 34,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'amd',
    pattern: /radeon(?:\(tm\))?\s*880\s*m\b/i,
    modelName: 'AMD Radeon 880M Graphics',
    series: 'Radeon APU',
    archLabel: 'RDNA 3.5',
    vramGb: 6,
    computeScore: 31,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'amd',
    pattern: /radeon(?:\(tm\))?\s*780\s*m\b/i,
    modelName: 'AMD Radeon 780M Graphics',
    series: 'Radeon APU',
    archLabel: 'RDNA 3',
    vramGb: 4,
    computeScore: 28,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'amd',
    pattern: /radeon(?:\(tm\))?\s*(760|680|660)\s*m\b/i,
    modelName: 'AMD Radeon 680M/760M Graphics',
    series: 'Radeon APU',
    archLabel: 'RDNA 2/3',
    vramGb: 4,
    computeScore: 24,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'amd',
    pattern: /radeon(?:\(tm\))?\s*vega\s*\d+/i,
    modelName: 'AMD Radeon Vega Integrated',
    series: 'Radeon APU',
    archLabel: 'Vega iGPU',
    vramGb: 2,
    computeScore: 16,
    formFactorOverride: 'integrated',
  },

  // --------------------------------------------------------------------------
  // Intel Arc / Iris / UHD (Graceful Non-NVIDIA/AMD Support)
  // --------------------------------------------------------------------------
  {
    vendor: 'intel',
    pattern: /arc\s*b580\b/i,
    modelName: 'Intel Arc B580',
    series: 'Arc Battlemage',
    archLabel: 'Xe2',
    vramGb: 12,
    computeScore: 60,
  },
  {
    vendor: 'intel',
    pattern: /arc\s*b570\b/i,
    modelName: 'Intel Arc B570',
    series: 'Arc Battlemage',
    archLabel: 'Xe2',
    vramGb: 10,
    computeScore: 54,
  },
  {
    vendor: 'intel',
    pattern: /arc\s*a770\b/i,
    modelName: 'Intel Arc A770',
    series: 'Arc Alchemist',
    archLabel: 'Xe-HPG',
    vramGb: 16,
    vramVariantsGb: [8, 16],
    computeScore: 56,
  },
  {
    vendor: 'intel',
    pattern: /arc\s*a750\b/i,
    modelName: 'Intel Arc A750',
    series: 'Arc Alchemist',
    archLabel: 'Xe-HPG',
    vramGb: 8,
    computeScore: 50,
  },
  {
    vendor: 'intel',
    pattern: /arc\s*a580\b/i,
    modelName: 'Intel Arc A580',
    series: 'Arc Alchemist',
    archLabel: 'Xe-HPG',
    vramGb: 8,
    computeScore: 42,
  },
  {
    vendor: 'intel',
    pattern: /arc\s*a380\b/i,
    modelName: 'Intel Arc A380',
    series: 'Arc Alchemist',
    archLabel: 'Xe-HPG',
    vramGb: 6,
    computeScore: 26,
  },
  {
    vendor: 'intel',
    pattern: /iris\s*xe|uhd\s*graphics|hd\s*graphics/i,
    modelName: 'Intel Integrated Graphics',
    series: 'Intel iGPU',
    archLabel: 'Xe / Gen',
    vramGb: 2,
    computeScore: 16,
    formFactorOverride: 'integrated',
  },

  // --------------------------------------------------------------------------
  // Apple Silicon (Graceful macOS Support)
  // --------------------------------------------------------------------------
  {
    vendor: 'apple',
    pattern: /apple\s*m[234]\s*(ultra|max)\b/i,
    modelName: 'Apple Silicon Max/Ultra',
    series: 'Apple M-Series',
    archLabel: 'Apple GPU',
    vramGb: 24,
    computeScore: 82,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'apple',
    pattern: /apple\s*m[1234]\s*pro\b/i,
    modelName: 'Apple Silicon Pro',
    series: 'Apple M-Series',
    archLabel: 'Apple GPU',
    vramGb: 12,
    computeScore: 60,
    formFactorOverride: 'integrated',
  },
  {
    vendor: 'apple',
    pattern: /apple\s*m[1234]\b/i,
    modelName: 'Apple Silicon',
    series: 'Apple M-Series',
    archLabel: 'Apple GPU',
    vramGb: 8,
    computeScore: 44,
    formFactorOverride: 'integrated',
  },
];

// ============================================================================
// 3. Raw Hardware Signal Extraction & Parsing Helpers
// ============================================================================

export interface RawGpuSignals {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  isFallbackAdapter: boolean;
  webglRenderer: string;
  webglVendor: string;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxTextureDimension2D: number;
  timestampQuerySupported: boolean;
  float32FilterableSupported: boolean;
  deviceMemoryGb?: number;
}

/**
 * Safely probe WebGL WEBGL_debug_renderer_info to obtain exact GPU model strings
 * (e.g. "ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Ti ...)" or "AMD Radeon RX 7800 XT")
 * when WebGPU adapter.info.description is masked/empty by the browser.
 * Immediately disposes the temporary WebGL context to avoid resource leaks.
 */
export function probeWebGLGpuInfo(): { renderer: string; vendor: string } {
  if (typeof document === 'undefined') {
    return { renderer: '', vendor: '' };
  }
  try {
    const canvas = document.createElement('canvas');
    canvas.width = 1;
    canvas.height = 1;
    const attrs: WebGLContextAttributes = {
      powerPreference: 'high-performance',
      failIfMajorPerformanceCaveat: false,
      antialias: false,
      depth: false,
      stencil: false,
      alpha: false,
    };
    const gl =
      (canvas.getContext('webgl2', attrs) as WebGL2RenderingContext | null) ??
      (canvas.getContext('webgl', attrs) as WebGLRenderingContext | null);
    if (!gl) return { renderer: '', vendor: '' };

    let renderer = '';
    let vendor = '';
    const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
    if (debugExt) {
      renderer = String(gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL) || '');
      vendor = String(gl.getParameter(debugExt.UNMASKED_VENDOR_WEBGL) || '');
    } else {
      renderer = String(gl.getParameter(gl.RENDERER) || '');
      vendor = String(gl.getParameter(gl.VENDOR) || '');
    }

    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return { renderer, vendor };
  } catch {
    return { renderer: '', vendor: '' };
  }
}

export function detectVendorFromText(text: string): GpuVendor {
  const s = text.toLowerCase();
  if (!s.trim()) return 'unknown';
  if (
    s.includes('swiftshader') ||
    s.includes('llvmpipe') ||
    s.includes('microsoft basic render') ||
    s.includes('warp') ||
    s.includes('software')
  ) {
    return 'software';
  }
  if (
    s.includes('nvidia') ||
    s.includes('geforce') ||
    s.includes('quadro') ||
    s.includes('rtx ') ||
    s.includes('gtx ') ||
    s.includes('0x10de') ||
    /\b10de\b/.test(s)
  ) {
    return 'nvidia';
  }
  if (
    s.includes('amd') ||
    s.includes('radeon') ||
    s.includes('ati ') ||
    s.includes('advanced micro devices') ||
    s.includes('rdna') ||
    s.includes('gcn') ||
    s.includes('0x1002') ||
    s.includes('0x1022') ||
    /\b1002\b/.test(s)
  ) {
    return 'amd';
  }
  if (
    s.includes('intel') ||
    s.includes('iris') ||
    s.includes('uhd graphics') ||
    s.includes('0x8086') ||
    /\b8086\b/.test(s)
  ) {
    return 'intel';
  }
  if (s.includes('apple')) return 'apple';
  if (s.includes('qualcomm') || s.includes('adreno')) return 'qualcomm';
  if (s.includes('arm') || s.includes('mali')) return 'arm';
  return 'unknown';
}

export function getVendorDisplayLabel(vendor: GpuVendor): string {
  switch (vendor) {
    case 'nvidia':
      return 'NVIDIA';
    case 'amd':
      return 'AMD';
    case 'intel':
      return 'Intel';
    case 'apple':
      return 'Apple';
    case 'qualcomm':
      return 'Qualcomm';
    case 'arm':
      return 'ARM';
    case 'software':
      return '软件渲染';
    default:
      return 'WebGPU';
  }
}

function formatArchitectureLabel(vendor: GpuVendor, archRaw: string): string {
  const a = archRaw.trim().toLowerCase();
  if (!a) return '';
  const map: Record<string, string> = {
    blackwell: 'Blackwell',
    'ada-lovelace': 'Ada Lovelace',
    ada: 'Ada Lovelace',
    ampere: 'Ampere',
    turing: 'Turing',
    volta: 'Volta',
    pascal: 'Pascal',
    maxwell: 'Maxwell',
    'rdna-4': 'RDNA 4',
    rdna4: 'RDNA 4',
    'rdna-3': 'RDNA 3',
    rdna3: 'RDNA 3',
    'rdna-2': 'RDNA 2',
    rdna2: 'RDNA 2',
    'rdna-1': 'RDNA 1',
    rdna1: 'RDNA 1',
    'gcn-5': 'GCN 5 (Vega)',
    'gcn-4': 'GCN 4 (Polaris)',
    'gcn-3': 'GCN 3',
    'xe-2': 'Xe2',
    'xe-lpg': 'Xe-LPG',
    'xe-hpg': 'Xe-HPG',
    'gen-12lp': 'Gen12 (Xe)',
    'metal-3': 'Apple Metal 3',
    'metal-2': 'Apple Metal 2',
  };
  if (map[a]) return map[a];
  if (vendor === 'amd' && a.includes('rdna')) return a.toUpperCase().replace('-', ' ');
  return archRaw.charAt(0).toUpperCase() + archRaw.slice(1);
}

/**
 * Clean ANGLE / Direct3D / OpenGL wrapper noise to extract a readable GPU model string.
 * Example:
 *   "ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 Ti (0x00002782) Direct3D11 vs_5_0 ps_5_0, D3D11)"
 *   -> "NVIDIA GeForce RTX 4070 Ti"
 */
export function cleanRendererModelString(raw: string): string {
  let s = raw.trim();
  if (!s) return '';

  // Unwrap ANGLE (Vendor, Device (0x...) Direct3D11 ..., D3D11)
  const angleMatch = s.match(/^ANGLE\s*\(([^,]+),\s*([^,)]+(?:\([^)]*\))?[^,]*)/i);
  if (angleMatch && angleMatch[2]) {
    s = angleMatch[2].trim();
  }

  // Strip trailing Direct3D / OpenGL / Vulkan / PCIe / hex device IDs
  s = s
    .replace(/\s*\(0x[0-9a-f]+\)/gi, '')
    .replace(/\s*\(TM\)/gi, '')
    .replace(/\s*\(R\)/gi, '')
    .replace(/\s+Direct3D\d+.*$/i, '')
    .replace(/\s+OpenGL.*$/i, '')
    .replace(/\s+Vulkan.*$/i, '')
    .replace(/\s+vs_\d+_\d+.*$/i, '')
    .replace(/\/PCIe\/SSE2.*$/i, '')
    .replace(/\s+/g, ' ')
    .trim();

  return s;
}

function parseExplicitVramGb(text: string): number | null {
  const m = text.match(/\b(2|3|4|6|8|10|11|12|16|20|24|32|48|64|80)\s*gb\b/i);
  if (!m) return null;
  const val = Number(m[1]);
  return Number.isFinite(val) && val > 0 ? val : null;
}

function detectLaptopIndicator(text: string): boolean {
  return /\b(laptop|mobile|max-q|notebook|with max-q)\b/i.test(text);
}

function detectIntegratedIndicator(vendor: GpuVendor, text: string): boolean {
  const s = text.toLowerCase();
  if (vendor === 'apple') return true;
  if (vendor === 'amd') {
    if (/\brx\s*\d{3,4}/i.test(s) || /radeon\s*pro\s*w/i.test(s) || /radeon\s*vii/i.test(s)) {
      return false;
    }
    if (
      /radeon(?:\(tm\))?\s*graphics\b/i.test(s) ||
      /radeon(?:\(tm\))?\s*(660|680|740|760|780|860|880|890)m\b/i.test(s) ||
      /radeon(?:\(tm\))?\s*vega\s*\d+/i.test(s)
    ) {
      return true;
    }
  }
  if (vendor === 'intel') {
    if (/arc\s*[ab]\d{3}/i.test(s) && !/arc\(tm\)\s*graphics/i.test(s)) {
      return false;
    }
    return true;
  }
  return false;
}

/**
 * Fallback VRAM & compute estimation when browser privacy settings hide the exact GPU model name
 * (e.g. adapter.info only provides vendor="nvidia", architecture="ada-lovelace" + WebGPU limits).
 */
function estimateFromArchitectureAndLimits(
  vendor: GpuVendor,
  archRaw: string,
  maxBufferSize: number,
  isIntegrated: boolean,
  isFallbackAdapter: boolean,
  deviceMemoryGb?: number,
): { vramGb: number; computeScore: number; archLabel: string } {
  const arch = archRaw.toLowerCase();
  const maxBufGb = maxBufferSize / (1024 * 1024 * 1024);

  if (isFallbackAdapter || vendor === 'software') {
    return { vramGb: 2, computeScore: 10, archLabel: 'Software' };
  }

  if (vendor === 'nvidia') {
    if (arch.includes('blackwell')) {
      return {
        vramGb: maxBufGb >= 2 ? 16 : 12,
        computeScore: 84,
        archLabel: 'Blackwell',
      };
    }
    if (arch.includes('ada')) {
      return {
        vramGb: maxBufGb >= 2 ? 12 : 8,
        computeScore: 76,
        archLabel: 'Ada Lovelace',
      };
    }
    if (arch.includes('ampere')) {
      return {
        vramGb: maxBufGb >= 2 ? 10 : 8,
        computeScore: 68,
        archLabel: 'Ampere',
      };
    }
    if (arch.includes('turing')) {
      return {
        vramGb: maxBufGb >= 2 ? 8 : 6,
        computeScore: 52,
        archLabel: 'Turing',
      };
    }
    if (arch.includes('pascal')) {
      return {
        vramGb: maxBufGb >= 2 ? 8 : 4,
        computeScore: 38,
        archLabel: 'Pascal',
      };
    }
    // Generic NVIDIA discrete fallback
    return {
      vramGb: maxBufGb >= 2 ? 8 : 6,
      computeScore: maxBufGb >= 2 ? 62 : 44,
      archLabel: formatArchitectureLabel(vendor, archRaw) || 'NVIDIA GPU',
    };
  }

  if (vendor === 'amd') {
    if (isIntegrated) {
      const sharedVram = deviceMemoryGb && deviceMemoryGb >= 32 ? 6 : 4;
      const isNewApu = arch.includes('rdna-3') || arch.includes('rdna3') || arch.includes('rdna-4');
      return {
        vramGb: sharedVram,
        computeScore: isNewApu ? 28 : 20,
        archLabel: formatArchitectureLabel(vendor, archRaw) || 'Radeon APU',
      };
    }
    if (arch.includes('rdna-4') || arch.includes('rdna4')) {
      return { vramGb: 16, computeScore: 82, archLabel: 'RDNA 4' };
    }
    if (arch.includes('rdna-3') || arch.includes('rdna3')) {
      return {
        vramGb: maxBufGb >= 2 ? 16 : 8,
        computeScore: maxBufGb >= 2 ? 76 : 56,
        archLabel: 'RDNA 3',
      };
    }
    if (arch.includes('rdna-2') || arch.includes('rdna2')) {
      return {
        vramGb: maxBufGb >= 2 ? 12 : 8,
        computeScore: maxBufGb >= 2 ? 64 : 48,
        archLabel: 'RDNA 2',
      };
    }
    if (arch.includes('rdna-1') || arch.includes('rdna1')) {
      return { vramGb: 8, computeScore: 46, archLabel: 'RDNA 1' };
    }
    if (arch.includes('gcn')) {
      return { vramGb: 6, computeScore: 32, archLabel: formatArchitectureLabel(vendor, archRaw) };
    }
    return {
      vramGb: maxBufGb >= 2 ? 8 : 6,
      computeScore: maxBufGb >= 2 ? 58 : 42,
      archLabel: formatArchitectureLabel(vendor, archRaw) || 'Radeon GPU',
    };
  }

  if (vendor === 'apple') {
    const unifiedVram = deviceMemoryGb && deviceMemoryGb >= 32 ? 16 : 8;
    return {
      vramGb: unifiedVram,
      computeScore: unifiedVram >= 16 ? 64 : 46,
      archLabel: formatArchitectureLabel(vendor, archRaw) || 'Apple Silicon',
    };
  }

  if (vendor === 'intel') {
    if (!isIntegrated && maxBufGb >= 2) {
      return { vramGb: 8, computeScore: 46, archLabel: formatArchitectureLabel(vendor, archRaw) || 'Intel Arc' };
    }
    return { vramGb: 2, computeScore: 18, archLabel: formatArchitectureLabel(vendor, archRaw) || 'Intel iGPU' };
  }

  return {
    vramGb: maxBufGb >= 2 ? 8 : 4,
    computeScore: maxBufGb >= 2 ? 48 : 24,
    archLabel: formatArchitectureLabel(vendor, archRaw) || 'WebGPU',
  };
}

// ============================================================================
// 4. Core Recommendation Engine (VRAM + GPU Model Score -> Auto Quality Tier)
// ============================================================================

export function recommendQualityTier(
  vramGb: number,
  computeScore: number,
  formFactor: GpuFormFactor,
  isFallbackAdapter: boolean,
): RenderQualityTier {
  if (isFallbackAdapter || formFactor === 'software') {
    return 'eco';
  }

  // Flagship tier: needs BOTH >=12GB VRAM (for 1M particles + 4xMSAA 2xDPR + 2048^2 CSM) and flagship compute
  if (vramGb >= 12 && computeScore >= 76) {
    return 'extreme';
  }

  // High-end Ultra tier: >=8GB VRAM with upper-mid/high GPU compute, OR >=12GB mid-high card (e.g. RTX 3060 12GB / RX 6700 XT)
  if ((vramGb >= 8 && computeScore >= 52) || (vramGb >= 12 && computeScore >= 46)) {
    return 'ultra';
  }

  // Mainstream Balanced tier: >=6GB VRAM with solid compute, or 8GB older/entry card (e.g. RX 580 8GB / RTX 3050 8GB)
  if (vramGb >= 6 && computeScore >= 30) {
    return 'balanced';
  }

  // Entry-level <=4GB discrete GPU or integrated GPU -> Eco compatibility tier
  return 'eco';
}

function buildRecommendationReason(
  vendorLabel: string,
  modelName: string,
  vramGb: number,
  vramSource: VramDetectionSource,
  tier: RenderQualityTier,
  formFactor: GpuFormFactor,
): string {
  const preset = QUALITY_PRESETS[tier];
  const vramNote =
    vramSource === 'user_override'
      ? `${vramGb}GB 显存（手动校准）`
      : vramSource === 'estimated'
        ? `约 ${vramGb}GB 显存（架构估算）`
        : `${vramGb}GB 显存`;
  const formTag =
    formFactor === 'laptop'
      ? '移动独显'
      : formFactor === 'integrated'
        ? '集成核显'
        : formFactor === 'software'
          ? '软件光栅'
          : '桌面独显';
  const displayModel = modelName.startsWith(vendorLabel) ? modelName : `${vendorLabel} ${modelName}`;
  return `识别到 ${displayModel}（${formTag} · ${vramNote}），自动匹配「${preset.label}」档位`;
}

/**
 * Pure, deterministic GPU hardware analyzer.
 * Fuses WebGPU adapter.info + limits + WebGL unmasked renderer (vendor-verified) into a complete GpuHardwareProfile.
 */
export function analyzeGpuHardware(signals: RawGpuSignals): GpuHardwareProfile {
  const webgpuText = [signals.vendor, signals.architecture, signals.device, signals.description]
    .filter(Boolean)
    .join(' ');
  const webglText = [signals.webglVendor, signals.webglRenderer].filter(Boolean).join(' ');

  const webgpuVendor = signals.isFallbackAdapter
    ? 'software'
    : detectVendorFromText(webgpuText);
  const webglVendor = detectVendorFromText(webglText);

  // Guard hybrid laptops: only use WebGL renderer string to enrich model detection
  // when WebGL resolved the SAME vendor as WebGPU (or when WebGPU vendor is unknown).
  const webglMatchesWebgpu =
    webglVendor !== 'unknown' &&
    (webgpuVendor === 'unknown' || webglVendor === webgpuVendor);

  const vendor: GpuVendor =
    signals.isFallbackAdapter
      ? 'software'
      : webgpuVendor !== 'unknown'
        ? webgpuVendor
        : webglVendor;

  const matchSourceText = webglMatchesWebgpu
    ? `${signals.description} ${signals.device} ${signals.webglRenderer}`
    : `${signals.description} ${signals.device}`;

  const isLaptop = detectLaptopIndicator(matchSourceText);
  const isIntegratedHint = detectIntegratedIndicator(vendor, matchSourceText);
  const explicitVramGb = parseExplicitVramGb(matchSourceText);

  // Match against NVIDIA / AMD / Intel / Apple GPU model database
  let matchedEntry: GpuModelEntry | null = null;
  for (const entry of GPU_MODEL_DATABASE) {
    if (vendor !== 'unknown' && entry.vendor !== vendor) continue;
    if (entry.pattern.test(matchSourceText)) {
      matchedEntry = entry;
      break;
    }
  }

  // Secondary cross-vendor search if WebGPU vendor string was blank/unrecognized
  if (!matchedEntry && vendor === 'unknown') {
    for (const entry of GPU_MODEL_DATABASE) {
      if (entry.pattern.test(matchSourceText)) {
        matchedEntry = entry;
        break;
      }
    }
  }

  let finalVendor: GpuVendor = matchedEntry ? matchedEntry.vendor : vendor;
  if (signals.isFallbackAdapter) finalVendor = 'software';
  const finalVendorLabel = getVendorDisplayLabel(finalVendor);

  let modelName = '';
  let series = '';
  let architectureLabel = formatArchitectureLabel(finalVendor, signals.architecture);
  let formFactor: GpuFormFactor = signals.isFallbackAdapter
    ? 'software'
    : isIntegratedHint
      ? 'integrated'
      : isLaptop
        ? 'laptop'
        : finalVendor === 'nvidia' || finalVendor === 'amd'
          ? 'discrete'
          : 'unknown';

  let vramGb = 8;
  let vramSource: VramDetectionSource = 'estimated';
  let vramVariantsGb: readonly number[] | undefined;
  let computeScore = 50;

  if (matchedEntry && !signals.isFallbackAdapter) {
    formFactor = matchedEntry.formFactorOverride ?? (isLaptop ? 'laptop' : 'discrete');
    const useLaptopSpec = formFactor === 'laptop' && matchedEntry.laptopVramGb !== undefined;
    modelName =
      formFactor === 'laptop' && !/laptop|m\b|s\b/i.test(matchedEntry.modelName)
        ? `${matchedEntry.modelName} Laptop`
        : matchedEntry.modelName;
    series = matchedEntry.series;
    architectureLabel = matchedEntry.archLabel || architectureLabel;

    vramGb = useLaptopSpec ? matchedEntry.laptopVramGb! : matchedEntry.vramGb;
    vramVariantsGb = useLaptopSpec
      ? (matchedEntry.laptopVramVariantsGb ?? matchedEntry.vramVariantsGb)
      : matchedEntry.vramVariantsGb;
    computeScore =
      useLaptopSpec && matchedEntry.laptopComputeScore !== undefined
        ? matchedEntry.laptopComputeScore
        : isLaptop && matchedEntry.formFactorOverride === undefined
          ? Math.max(15, Math.round(matchedEntry.computeScore * 0.88))
          : matchedEntry.computeScore;

    if (explicitVramGb !== null) {
      vramGb = explicitVramGb;
      vramSource = 'parsed';
    } else {
      vramSource = 'database';
    }
  } else {
    const cleanedWebgpu = cleanRendererModelString(signals.description);
    const cleanedWebgl = webglMatchesWebgpu ? cleanRendererModelString(signals.webglRenderer) : '';
    const bestClean =
      cleanedWebgpu && cleanedWebgpu !== 'WebGPU Hardware Adapter'
        ? cleanedWebgpu
        : cleanedWebgl;

    const est = estimateFromArchitectureAndLimits(
      finalVendor,
      signals.architecture,
      signals.maxBufferSize,
      formFactor === 'integrated',
      signals.isFallbackAdapter,
      signals.deviceMemoryGb,
    );

    architectureLabel = est.archLabel || architectureLabel;
    computeScore = isLaptop && formFactor !== 'integrated'
      ? Math.max(15, Math.round(est.computeScore * 0.88))
      : est.computeScore;
    vramGb = explicitVramGb ?? est.vramGb;
    vramSource = explicitVramGb !== null ? 'parsed' : 'estimated';

    if (bestClean) {
      modelName = bestClean;
    } else if (finalVendor === 'nvidia') {
      modelName = architectureLabel ? `NVIDIA ${architectureLabel} GPU` : 'NVIDIA GeForce GPU';
    } else if (finalVendor === 'amd') {
      modelName =
        formFactor === 'integrated'
          ? `AMD Radeon ${architectureLabel || 'Integrated'} Graphics`
          : `AMD Radeon ${architectureLabel || 'RX'} GPU`;
    } else if (finalVendor === 'software') {
      modelName = 'Software Fallback Adapter';
    } else {
      modelName = `${finalVendorLabel} ${architectureLabel || 'WebGPU'} Adapter`.trim();
    }

    series =
      finalVendor === 'nvidia'
        ? 'NVIDIA GPU'
        : finalVendor === 'amd'
          ? 'AMD Radeon'
          : `${finalVendorLabel} Graphics`;
  }

  // Enforce WebGPU buffer limit sanity check (very low maxBufferSize prevents Extreme)
  if (signals.maxBufferSize > 0 && signals.maxBufferSize < 512 * 1024 * 1024) {
    computeScore = Math.min(computeScore, 45);
    vramGb = Math.min(vramGb, 4);
  }

  const recommendedTier = recommendQualityTier(
    vramGb,
    computeScore,
    formFactor,
    signals.isFallbackAdapter,
  );

  const recommendationReason = buildRecommendationReason(
    finalVendorLabel,
    modelName,
    vramGb,
    vramSource,
    recommendedTier,
    formFactor,
  );

  return {
    vendor: finalVendor,
    vendorLabel: finalVendorLabel,
    rawVendor: signals.vendor || '',
    architecture: signals.architecture || '',
    architectureLabel: architectureLabel || 'Unknown',
    rawDescription: signals.description || '',
    webglRenderer: signals.webglRenderer || '',
    webglVendor: signals.webglVendor || '',
    modelName,
    series,
    formFactor,
    vramGb,
    vramSource,
    vramVariantsGb,
    computeScore,
    recommendedTier,
    recommendationReason,
    isFallbackAdapter: signals.isFallbackAdapter,
    maxBufferSize: signals.maxBufferSize,
    maxStorageBufferBindingSize: signals.maxStorageBufferBindingSize,
    maxTextureDimension2D: signals.maxTextureDimension2D,
    timestampQuerySupported: signals.timestampQuerySupported,
    float32FilterableSupported: signals.float32FilterableSupported,
  };
}

/**
 * Profile a live WebGPU GPUAdapter + GPUDevice in the browser.
 */
export function profileWebGpuAdapter(
  adapter: GPUAdapter,
  device: GPUDevice,
  timestampQuerySupported: boolean,
  float32FilterableSupported: boolean,
): GpuHardwareProfile {
  const info = adapter.info;
  const webgl = probeWebGLGpuInfo();
  const navMem =
    typeof navigator !== 'undefined' && 'deviceMemory' in navigator
      ? Number((navigator as Navigator & { deviceMemory?: number }).deviceMemory)
      : undefined;

  return analyzeGpuHardware({
    vendor: info?.vendor || '',
    architecture: info?.architecture || '',
    device: info?.device || '',
    description: info?.description || '',
    isFallbackAdapter: Boolean((adapter as GPUAdapter & { isFallbackAdapter?: boolean }).isFallbackAdapter),
    webglRenderer: webgl.renderer,
    webglVendor: webgl.vendor,
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    timestampQuerySupported,
    float32FilterableSupported,
    deviceMemoryGb: Number.isFinite(navMem) ? navMem : undefined,
  });
}

/**
 * Re-evaluate the recommended tier when a user manually calibrates their VRAM capacity
 * (useful for models with multiple VRAM configurations,
 * or browsers that mask the exact model string).
 */
export function recomputeProfileWithVramOverride(
  profile: GpuHardwareProfile,
  overrideVramGb: number,
): GpuHardwareProfile {
  const vramGb = Math.max(2, Math.min(80, Math.round(overrideVramGb)));
  // Adjust compute score smoothly if VRAM was previously estimated without an exact model match
  let adjustedScore = profile.computeScore;
  if (profile.vramSource === 'estimated') {
    if (vramGb >= 16) adjustedScore = Math.max(adjustedScore, 82);
    else if (vramGb >= 12) adjustedScore = Math.max(adjustedScore, 76);
    else if (vramGb >= 8) adjustedScore = Math.max(adjustedScore, 60);
    else if (vramGb >= 6) adjustedScore = Math.min(Math.max(adjustedScore, 42), 51);
    else adjustedScore = Math.min(adjustedScore, 28);
  }

  const recommendedTier = recommendQualityTier(
    vramGb,
    adjustedScore,
    profile.formFactor,
    profile.isFallbackAdapter,
  );

  return {
    ...profile,
    vramGb,
    vramSource: 'user_override',
    computeScore: adjustedScore,
    recommendedTier,
    recommendationReason: buildRecommendationReason(
      profile.vendorLabel,
      profile.modelName,
      vramGb,
      'user_override',
      recommendedTier,
      profile.formFactor,
    ),
  };
}
