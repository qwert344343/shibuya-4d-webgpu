/**
 * Shibuya-4D WebGPU — Floating What-If Spatial Editing Toolbar
 * Top-center industrial sci-fi toolbar for 4 real-time GPU brushes + Hydro Profile tool,
 * contextual parameter controls, Undo, and Clear All.
 */

import {
  Activity,
  Building2,
  Droplet,
  Hammer,
  MousePointer2,
  Shield,
  Trash2,
  Trees,
  Undo2,
  Waves,
} from 'lucide-react';
import type { WhatIfSummary, WhatIfToolParams, WhatIfToolType } from '../types/sim';

export interface WhatIfToolbarProps {
  activeTool: WhatIfToolType;
  params: WhatIfToolParams;
  summary: WhatIfSummary;
  onSelectTool: (tool: WhatIfToolType) => void;
  onUpdateParams: (patch: Partial<WhatIfToolParams>) => void;
  onUndo: () => void;
  onClearAll: () => void;
}

const TOOL_BUTTONS: readonly {
  id: WhatIfToolType;
  label: string;
  shortHint: string;
  accent: string;
  icon: typeof MousePointer2;
}[] = [
  {
    id: 'none',
    label: '漫游',
    shortHint: '左键旋转 · 右键平移 (Esc)',
    accent: 'cyan',
    icon: MousePointer2,
  },
  {
    id: 'floodwall',
    label: '防洪堤墙',
    shortHint: '左键拖拽绘制挡水防洪墙（实时截断水流）',
    accent: 'amber',
    icon: Shield,
  },
  {
    id: 'building',
    label: '建/拆塔楼',
    shortHint: '左键点击放置新摩天楼或拆除已有建筑',
    accent: 'teal',
    icon: Building2,
  },
  {
    id: 'sponge',
    label: '海绵绿地',
    shortHint: '左键涂抹透水海绵区（提升土壤下渗率 +I）',
    accent: 'emerald',
    icon: Trees,
  },
  {
    id: 'pump',
    label: '抽水泵站',
    shortHint: '左键点击布设应急强排泵站（+D 排水波纹）',
    accent: 'sky',
    icon: Waves,
  },
  {
    id: 'profile',
    label: '水文剖面',
    shortHint: '左键拖拽拉出剖面线 A→B（20Hz 实时纵断面）',
    accent: 'fuchsia',
    icon: Activity,
  },
];

function getActiveClasses(accent: string): string {
  switch (accent) {
    case 'amber':
      return 'border-amber-400/60 bg-amber-500/20 text-amber-100 shadow-[0_0_12px_rgba(245,158,11,0.28)]';
    case 'teal':
      return 'border-teal-400/60 bg-teal-500/20 text-teal-100 shadow-[0_0_12px_rgba(20,184,166,0.28)]';
    case 'emerald':
      return 'border-emerald-400/60 bg-emerald-500/20 text-emerald-100 shadow-[0_0_12px_rgba(16,185,129,0.28)]';
    case 'sky':
      return 'border-sky-400/60 bg-sky-500/20 text-sky-100 shadow-[0_0_12px_rgba(56,189,248,0.28)]';
    case 'fuchsia':
      return 'border-fuchsia-400/60 bg-fuchsia-500/20 text-fuchsia-100 shadow-[0_0_12px_rgba(232,121,249,0.28)]';
    default:
      return 'border-cyan-400/55 bg-cyan-500/20 text-cyan-100 shadow-[0_0_12px_rgba(34,211,238,0.22)]';
  }
}

export function WhatIfToolbar({
  activeTool,
  params,
  summary,
  onSelectTool,
  onUpdateParams,
  onUndo,
  onClearAll,
}: WhatIfToolbarProps) {
  const activeDef = TOOL_BUTTONS.find((t) => t.id === activeTool) ?? TOOL_BUTTONS[0];

  return (
    <div
      aria-label="What-If 实时空间编辑工具栏"
      className="pointer-events-none absolute top-3 left-1/2 z-30 flex max-w-[calc(100%-1.5rem)] -translate-x-1/2 flex-col items-center gap-1.5"
    >
      {/* Main Tool Pill Bar */}
      <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-1 rounded-2xl border border-cyan-500/30 bg-slate-950/90 p-1.5 shadow-2xl shadow-black/60 backdrop-blur-md">
        {TOOL_BUTTONS.map((tool) => {
          const Icon = tool.icon;
          const active = activeTool === tool.id;
          return (
            <button
              key={tool.id}
              type="button"
              onClick={() => onSelectTool(tool.id)}
              title={tool.shortHint}
              className={`flex cursor-pointer items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition-all ${
                active
                  ? getActiveClasses(tool.accent)
                  : 'border-transparent text-slate-300 hover:bg-slate-800/80 hover:text-white'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span className="whitespace-nowrap">{tool.label}</span>
            </button>
          );
        })}

        <div className="mx-1 h-5 w-px bg-slate-800" />

        {/* Undo & Clear All */}
        <button
          type="button"
          disabled={summary.totalOps === 0}
          onClick={onUndo}
          title="撤销上一步空间改造 (Ctrl+Z)"
          className="flex cursor-pointer items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-cyan-500/40 hover:bg-slate-800 hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
        >
          <Undo2 className="h-3.5 w-3.5" />
          <span>撤销</span>
          {summary.totalOps > 0 && (
            <span className="rounded bg-cyan-500/20 px-1 font-mono text-[10px] text-cyan-200">
              {summary.totalOps}
            </span>
          )}
        </button>

        <button
          type="button"
          disabled={summary.totalOps === 0}
          onClick={onClearAll}
          title="一键清除全部 What-If 改造"
          className="flex cursor-pointer items-center gap-1 rounded-xl border border-slate-800 bg-slate-900/80 px-2 py-1.5 text-xs font-medium text-slate-400 transition hover:border-rose-500/45 hover:bg-rose-500/15 hover:text-rose-200 disabled:cursor-not-allowed disabled:opacity-35"
        >
          <Trash2 className="h-3.5 w-3.5" />
          <span className="hidden xl:inline">清空</span>
        </button>
      </div>

      {/* Contextual Active Tool Parameter Strip */}
      {activeTool !== 'none' && (
        <div className="pointer-events-auto flex flex-wrap items-center justify-center gap-3 rounded-xl border border-slate-700/80 bg-slate-950/90 px-3.5 py-1.5 text-[11px] text-slate-200 shadow-xl backdrop-blur-md">
          {activeTool === 'floodwall' && (
            <>
              <div className="flex items-center gap-2">
                <span className="text-amber-300">堤墙高度</span>
                <input
                  type="range"
                  min={0.5}
                  max={5.0}
                  step={0.5}
                  value={params.floodwallHeightM}
                  onChange={(e) => onUpdateParams({ floodwallHeightM: Number(e.target.value) })}
                  className="h-1 w-24 cursor-pointer appearance-none rounded-full bg-slate-800 accent-amber-400"
                />
                <span className="w-10 font-mono font-semibold text-amber-200">
                  {params.floodwallHeightM.toFixed(1)}m
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-slate-400">宽度</span>
                <input
                  type="range"
                  min={4}
                  max={12}
                  step={2}
                  value={params.floodwallWidthM}
                  onChange={(e) => onUpdateParams({ floodwallWidthM: Number(e.target.value) })}
                  className="h-1 w-16 cursor-pointer appearance-none rounded-full bg-slate-800 accent-amber-400"
                />
                <span className="w-8 font-mono text-slate-200">{params.floodwallWidthM}m</span>
              </div>
            </>
          )}

          {activeTool === 'building' && (
            <>
              <div className="flex items-center rounded-lg border border-slate-800 bg-slate-900 p-0.5">
                <button
                  type="button"
                  onClick={() => onUpdateParams({ buildingMode: 'build' })}
                  className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    params.buildingMode === 'build'
                      ? 'bg-teal-500/25 text-teal-200'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Building2 className="h-3 w-3" />
                  <span>新建塔楼</span>
                </button>
                <button
                  type="button"
                  onClick={() => onUpdateParams({ buildingMode: 'demolish' })}
                  className={`flex cursor-pointer items-center gap-1 rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    params.buildingMode === 'demolish'
                      ? 'bg-rose-500/25 text-rose-200'
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  <Hammer className="h-3 w-3" />
                  <span>拆除建筑</span>
                </button>
              </div>

              {params.buildingMode === 'build' ? (
                <>
                  <div className="flex items-center gap-1.5">
                    <span className="text-teal-300">高度</span>
                    <input
                      type="range"
                      min={30}
                      max={250}
                      step={10}
                      value={params.buildingHeightM}
                      onChange={(e) => onUpdateParams({ buildingHeightM: Number(e.target.value) })}
                      className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-slate-800 accent-teal-400"
                    />
                    <span className="w-10 font-mono text-teal-200">{params.buildingHeightM}m</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="text-slate-400">长×宽</span>
                    <input
                      type="range"
                      min={20}
                      max={80}
                      step={10}
                      value={params.buildingWidthM}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        onUpdateParams({ buildingWidthM: v, buildingDepthM: v });
                      }}
                      className="h-1 w-16 cursor-pointer appearance-none rounded-full bg-slate-800 accent-teal-400"
                    />
                    <span className="font-mono text-slate-200">
                      {params.buildingWidthM}×{params.buildingDepthM}m
                    </span>
                  </div>
                </>
              ) : (
                <span className="text-rose-300/90">
                  点击任意现有 PLATEAU 建筑将其拆除并释放行洪通道
                </span>
              )}
            </>
          )}

          {activeTool === 'sponge' && (
            <>
              <div className="flex items-center gap-2">
                <span className="text-emerald-300">笔刷半径</span>
                <input
                  type="range"
                  min={20}
                  max={120}
                  step={5}
                  value={params.spongeRadiusM}
                  onChange={(e) => onUpdateParams({ spongeRadiusM: Number(e.target.value) })}
                  className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-slate-800 accent-emerald-400"
                />
                <span className="w-10 font-mono text-emerald-200">{params.spongeRadiusM}m</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-slate-400">透水下渗 +I</span>
                <input
                  type="range"
                  min={40}
                  max={200}
                  step={10}
                  value={params.spongeInfilMmh}
                  onChange={(e) => onUpdateParams({ spongeInfilMmh: Number(e.target.value) })}
                  className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-slate-800 accent-emerald-400"
                />
                <span className="font-mono text-emerald-200">+{params.spongeInfilMmh} mm/h</span>
              </div>
            </>
          )}

          {activeTool === 'pump' && (
            <>
              <div className="flex items-center gap-2">
                <Droplet className="h-3 w-3 text-sky-400" />
                <span className="text-sky-300">抽排半径</span>
                <input
                  type="range"
                  min={20}
                  max={80}
                  step={4}
                  value={params.pumpRadiusM}
                  onChange={(e) => onUpdateParams({ pumpRadiusM: Number(e.target.value) })}
                  className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-slate-800 accent-sky-400"
                />
                <span className="w-10 font-mono text-sky-200">{params.pumpRadiusM}m</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-slate-400">排涝能力 +D</span>
                <input
                  type="range"
                  min={150}
                  max={600}
                  step={25}
                  value={params.pumpDrainMmh}
                  onChange={(e) => onUpdateParams({ pumpDrainMmh: Number(e.target.value) })}
                  className="h-1 w-20 cursor-pointer appearance-none rounded-full bg-slate-800 accent-sky-400"
                />
                <span className="font-mono text-sky-200">+{params.pumpDrainMmh} mm/h</span>
              </div>
            </>
          )}

          {activeTool === 'profile' && (
            <span className="text-fuchsia-200">{activeDef.shortHint}</span>
          )}

          <span className="hidden border-l border-slate-800 pl-2.5 text-[10px] text-slate-400 xl:inline">
            右键平移 · Alt+左键旋转 · Esc 退出
          </span>
        </div>
      )}
    </div>
  );
}
