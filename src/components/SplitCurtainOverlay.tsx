/**
 * Shibuya-4D WebGPU — 3D Split-Screen Curtain Drag Overlay
 *
 * Synchronizes screen-space normalized divider `splitX` with render_water.wgsl,
 * render_terrain.wgsl, and render_whatif.wgsl for real-time 3D wipe comparison:
 *   - Mode A (baseline_vs_whatif): Left = Frozen Baseline | Right = Live What-If SWE
 *   - Mode B (swe_vs_truth)      : Left = Self-Developed SWE max_h | Right = PLATEAU 13113 Truth
 */

import { useCallback, useRef, useState } from 'react';
import { Columns2, MoveHorizontal, X } from 'lucide-react';
import type { CurtainMode, CurtainState } from '../types/sim';

export interface SplitCurtainOverlayProps {
  curtain: CurtainState;
  onSplitXChange: (splitX: number) => void;
  onModeChange: (mode: CurtainMode) => void;
}

export function SplitCurtainOverlay({
  curtain,
  onSplitXChange,
  onModeChange,
}: SplitCurtainOverlayProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const updateFromClientX = useCallback(
    (clientX: number) => {
      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 1) return;
      const nx = (clientX - rect.left) / rect.width;
      onSplitXChange(Math.max(0.05, Math.min(0.95, nx)));
    },
    [onSplitXChange],
  );

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      e.stopPropagation();
      e.preventDefault();
      setDragging(true);
      updateFromClientX(e.clientX);
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic events
      }
    },
    [updateFromClientX],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!dragging) return;
      e.stopPropagation();
      updateFromClientX(e.clientX);
    },
    [dragging, updateFromClientX],
  );

  const handlePointerUp = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    setDragging(false);
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
  }, []);

  if (curtain.mode === 'off') return null;

  const pct = curtain.splitX * 100;
  const isBaselineMode = curtain.mode === 'baseline_vs_whatif';

  const leftLabel = isBaselineMode ? '改造前 Baseline' : '自研 WebGPU SWE (2048²)';
  const leftSub = isBaselineMode ? '冻结基准快照' : 'max_h 浅水仿真';
  const rightLabel = isBaselineMode ? '改造后 What-If' : 'PLATEAU 官方真值 (13113)';
  const rightSub = isBaselineMode ? '防洪墙 / 海绵 / 泵站实时减损' : 'MLIT 想定浸水区域';

  return (
    <div
      ref={containerRef}
      aria-label="3D 卷帘分屏对比层"
      className="pointer-events-none absolute inset-0 z-10 overflow-hidden"
    >
      {/* Vertical glowing divider beam */}
      <div
        style={{ left: `${pct}%` }}
        className="absolute top-0 bottom-0 -translate-x-1/2"
      >
        <div
          className={`h-full w-[2px] transition-colors ${
            dragging
              ? 'bg-cyan-300 shadow-[0_0_18px_rgba(34,211,238,0.95)]'
              : 'bg-cyan-400/85 shadow-[0_0_12px_rgba(34,211,238,0.75)]'
          }`}
        />

        {/* Wide invisible hit target + interactive circular drag handle */}
        <div
          role="slider"
          aria-label="拖动 3D 卷帘分割线"
          aria-valuemin={5}
          aria-valuemax={95}
          aria-valuenow={Math.round(pct)}
          tabIndex={0}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onDoubleClick={() => onSplitXChange(0.5)}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft') {
              e.preventDefault();
              onSplitXChange(Math.max(0.05, curtain.splitX - 0.02));
            } else if (e.key === 'ArrowRight') {
              e.preventDefault();
              onSplitXChange(Math.min(0.95, curtain.splitX + 0.02));
            }
          }}
          title="左右拖拽对比（双击复位至 50%）"
          className="pointer-events-auto absolute top-1/2 left-1/2 flex h-full w-9 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize items-center justify-center select-none"
        >
          <div
            className={`flex h-11 w-11 items-center justify-center rounded-full border-2 backdrop-blur-md transition-transform ${
              dragging
                ? 'scale-110 border-cyan-200 bg-cyan-500/35 text-white shadow-[0_0_24px_rgba(34,211,238,0.85)]'
                : 'border-cyan-400/80 bg-slate-950/85 text-cyan-200 shadow-[0_0_18px_rgba(15,23,42,0.85)] hover:scale-105 hover:border-cyan-300'
            }`}
          >
            <MoveHorizontal className="h-5 w-5" />
          </div>
        </div>

        {/* Floating Left & Right Curtain Side Labels near top-center */}
        <div className="pointer-events-none absolute top-16 right-3 flex flex-col items-end">
          <div
            className={`rounded-lg border px-2.5 py-1 text-right shadow-lg backdrop-blur-md ${
              isBaselineMode
                ? 'border-amber-400/50 bg-slate-950/85 text-amber-100'
                : 'border-cyan-400/50 bg-slate-950/85 text-cyan-100'
            }`}
          >
            <div className="text-[11px] font-bold whitespace-nowrap">◀ {leftLabel}</div>
            <div className="font-mono text-[9px] whitespace-nowrap text-slate-400">{leftSub}</div>
          </div>
        </div>

        <div className="pointer-events-none absolute top-16 left-3 flex flex-col items-start">
          <div
            className={`rounded-lg border px-2.5 py-1 text-left shadow-lg backdrop-blur-md ${
              isBaselineMode
                ? 'border-emerald-400/50 bg-slate-950/85 text-emerald-100'
                : 'border-violet-400/50 bg-slate-950/85 text-violet-100'
            }`}
          >
            <div className="text-[11px] font-bold whitespace-nowrap">{rightLabel} ▶</div>
            <div className="font-mono text-[9px] whitespace-nowrap text-slate-400">{rightSub}</div>
          </div>
        </div>
      </div>

      {/* Compact Top-Bottom Curtain Status Pill */}
      <div className="pointer-events-auto absolute bottom-3 left-1/2 flex -translate-x-1/2 items-center gap-2 rounded-full border border-cyan-400/45 bg-slate-950/88 px-3 py-1 text-[11px] shadow-xl backdrop-blur-md">
        <Columns2 className="h-3.5 w-3.5 text-cyan-300" />
        <span className="font-semibold text-cyan-100">
          {isBaselineMode ? '3D 卷帘 A · Baseline vs What-If' : '3D 卷帘 B · 自研 SWE vs PLATEAU 官方真值'}
        </span>
        <span className="font-mono text-[10px] text-cyan-300">{Math.round(pct)}%</span>
        <button
          type="button"
          onClick={() => onModeChange('off')}
          title="关闭 3D 卷帘对比"
          className="ml-1 flex h-5 w-5 cursor-pointer items-center justify-center rounded-full bg-slate-800/90 text-slate-300 transition hover:bg-rose-500/30 hover:text-rose-200"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
    </div>
  );
}
