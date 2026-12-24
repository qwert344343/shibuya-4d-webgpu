/**
 * Shibuya-4D WebGPU — Cinematic 5-Act Story Mode Overlay
 *
 * Displays live Act progress pills (clickable to jump), crisp Chinese defense subtitles,
 * pause/resume toggle, and instant manual-takeover button (or press Esc / drag canvas).
 */

import { Clapperboard, Hand, Pause, Play, Square } from 'lucide-react';
import { STORY_ACTS } from '../engine/StoryDirector';
import type { StoryModeState } from '../types/sim';

export interface StoryModeOverlayProps {
  state: StoryModeState;
  onTogglePause: () => void;
  onJumpAct: (actIndex: number) => void;
  onStop: () => void;
}

function formatClock(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const mm = Math.floor(s / 60);
  const ss = s % 60;
  return `${String(mm).padStart(2, '0')}:${String(ss).padStart(2, '0')}`;
}

export function StoryModeOverlay({
  state,
  onTogglePause,
  onJumpAct,
  onStop,
}: StoryModeOverlayProps) {
  if (!state.active) return null;

  const totalPct =
    state.totalDurationSec > 0
      ? Math.min(100, (state.elapsedSec / state.totalDurationSec) * 100)
      : 0;

  return (
    <div
      aria-label="演示剧本字幕与进度控制"
      className="pointer-events-auto absolute bottom-11 left-1/2 z-30 w-[min(760px,calc(100%-26rem))] min-w-[420px] -translate-x-1/2 rounded-2xl border border-cyan-400/45 bg-slate-950/90 px-4 py-3 shadow-2xl shadow-black/80 backdrop-blur-md"
    >
      {/* Top Row: Act Badge + Act Jump Pills + Controls */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="flex h-6 w-6 items-center justify-center rounded-lg border border-cyan-400/45 bg-cyan-500/20 text-cyan-300">
            <Clapperboard className="h-3.5 w-3.5" />
          </span>
          <span className="rounded-md border border-cyan-500/35 bg-cyan-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-cyan-200">
            {state.badge}
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            {formatClock(state.elapsedSec)} / {formatClock(state.totalDurationSec)}
          </span>
        </div>

        {/* 5-Act Direct Jump Pills */}
        <div className="flex items-center gap-1">
          {STORY_ACTS.map((act) => {
            const isCurrent = act.index === state.actIndex;
            const isDone = act.index < state.actIndex;
            return (
              <button
                key={act.index}
                type="button"
                onClick={() => onJumpAct(act.index)}
                title={`跳转至第 ${act.index + 1} 幕：${act.title}`}
                className={`h-5 cursor-pointer rounded-md px-1.5 font-mono text-[10px] font-semibold transition ${
                  isCurrent
                    ? 'border border-cyan-300/70 bg-cyan-500/30 text-white shadow-[0_0_10px_rgba(34,211,238,0.35)]'
                    : isDone
                      ? 'border border-emerald-500/35 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25'
                      : 'border border-slate-700/80 bg-slate-900/80 text-slate-400 hover:border-slate-500 hover:text-slate-200'
                }`}
              >
                0{act.index + 1}
              </button>
            );
          })}
        </div>

        {/* Playback & Instant Manual Takeover Controls */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onTogglePause}
            title={state.paused ? '继续播放剧本' : '暂停剧本'}
            className="flex h-6 cursor-pointer items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-2 text-[10px] font-semibold text-slate-200 transition hover:border-cyan-400/50 hover:text-white"
          >
            {state.paused ? <Play className="h-3 w-3 text-emerald-400" /> : <Pause className="h-3 w-3 text-amber-300" />}
            <span>{state.paused ? '继续' : '暂停'}</span>
          </button>
          <button
            type="button"
            onClick={onStop}
            title="立即中断自动演示并接管手动控制 (快捷键 Esc)"
            className="flex h-6 cursor-pointer items-center gap-1 rounded-md border border-amber-400/45 bg-amber-500/15 px-2 text-[10px] font-semibold text-amber-200 transition hover:bg-amber-500/25"
          >
            <Hand className="h-3 w-3" />
            <span>中断接管</span>
          </button>
          <button
            type="button"
            onClick={onStop}
            title="结束演示剧本"
            className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md border border-slate-700 bg-slate-900 text-slate-400 transition hover:border-rose-500/50 hover:text-rose-300"
          >
            <Square className="h-3 w-3" />
          </button>
        </div>
      </div>

      {/* Main Title & Subtitle */}
      <div className="mt-2">
        <div className="text-sm font-bold tracking-wide text-white">{state.actTitle}</div>
        <p className="mt-0.5 text-xs leading-relaxed text-slate-300">{state.subtitle}</p>
      </div>

      {/* Progress Bar */}
      <div className="mt-2.5 flex items-center gap-2">
        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
          <div
            style={{ width: `${totalPct}%` }}
            className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-sky-400 to-emerald-400 transition-all duration-150"
          />
        </div>
        <span className="font-mono text-[9px] text-slate-400">
          按 Esc 或拖拽画面随时手动接管
        </span>
      </div>
    </div>
  );
}
