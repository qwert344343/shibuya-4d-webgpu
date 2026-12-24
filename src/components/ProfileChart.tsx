/**
 * Shibuya-4D WebGPU — 20 Hz Dynamic Hydrological Longitudinal Profile Chart
 * Renders real-time terrain elevation, What-If floodwall cross-sections, dynamic blue water surface,
 * velocity peak callouts, and interactive hover crosshair readout.
 */

import { useMemo, useState } from 'react';
import { Activity, X } from 'lucide-react';
import type { ProfileLineData } from '../types/sim';

export interface ProfileChartProps {
  data: ProfileLineData;
  onClose: () => void;
}

export function ProfileChart({ data, onClose }: ProfileChartProps) {
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);

  const svg = useMemo(() => {
    const W = 620;
    const H = 148;
    const padL = 38;
    const padR = 14;
    const padT = 14;
    const padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const minY = Math.floor(data.minElevM - 1.5);
    const maxY = Math.ceil(Math.max(data.maxElevM + 1.5, minY + 6.0));
    const spanY = Math.max(1, maxY - minY);
    const totalLen = Math.max(1, data.segment.lengthM);

    const toX = (dist: number) => padL + (dist / totalLen) * plotW;
    const toY = (elev: number) => padT + plotH - ((elev - minY) / spanY) * plotH;

    const pts = data.samples;
    const bedCoords = pts.map((p) => `${toX(p.distM).toFixed(1)},${toY(p.bedElevM).toFixed(1)}`);
    const waterCoords = pts.map(
      (p) => `${toX(p.distM).toFixed(1)},${toY(p.waterSurfaceM).toFixed(1)}`,
    );

    const baseLineY = (padT + plotH).toFixed(1);
    const bedLinePath = `M ${bedCoords.join(' L ')}`;
    const bedFillPath = `${bedLinePath} L ${toX(totalLen).toFixed(1)},${baseLineY} L ${toX(0).toFixed(1)},${baseLineY} Z`;

    const waterLinePath = `M ${waterCoords.join(' L ')}`;
    const reversedBed = [...bedCoords].reverse().join(' L ');
    const waterFillPath = `M ${waterCoords.join(' L ')} L ${reversedBed} Z`;

    // Floodwall bars along transect
    const wallBars = pts
      .filter((p) => p.wallHeightM > 0.1)
      .map((p) => ({
        x: toX(p.distM),
        yTop: toY(p.bedElevM + p.wallHeightM),
        yBot: toY(p.bedElevM),
      }));

    // Find peak velocity sample for callout
    let peakVelIdx = -1;
    let peakVel = 0.25;
    for (let i = 0; i < pts.length; i++) {
      if (pts[i].speedMs > peakVel && pts[i].waterDepthM > 0.02) {
        peakVel = pts[i].speedMs;
        peakVelIdx = i;
      }
    }

    // Y axis ticks (4 ticks)
    const yTicks: number[] = [];
    for (let i = 0; i <= 3; i++) {
      yTicks.push(minY + (spanY * i) / 3);
    }

    return {
      W,
      H,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      toX,
      toY,
      bedLinePath,
      bedFillPath,
      waterLinePath,
      waterFillPath,
      wallBars,
      peakVelIdx,
      yTicks,
    };
  }, [data]);

  const hovered =
    hoverIndex !== null && hoverIndex >= 0 && hoverIndex < data.samples.length
      ? data.samples[hoverIndex]
      : null;

  return (
    <section
      aria-label="动态水文纵断面剖面图"
      className="pointer-events-auto absolute bottom-3 left-1/2 z-30 w-[min(640px,calc(100%-1.5rem))] -translate-x-1/2 overflow-hidden rounded-2xl border border-fuchsia-500/35 bg-slate-950/92 shadow-2xl shadow-black/70 backdrop-blur-md xl:w-[min(640px,calc(100%-670px))]"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 px-3.5 py-2">
        <div className="flex items-center gap-2 whitespace-nowrap">
          <Activity className="h-4 w-4 shrink-0 text-fuchsia-400" />
          <h3 className="text-xs font-bold text-white">动态水文纵断面剖面图</h3>
          <span className="rounded border border-fuchsia-500/35 bg-fuchsia-500/15 px-1.5 py-0.2 font-mono text-[9px] text-fuchsia-200">
            20 Hz 实时
          </span>
        </div>

        <div className="flex items-center gap-3 whitespace-nowrap font-mono text-[10px]">
          <span className="text-slate-400">
            长度 <strong className="text-slate-100">{data.segment.lengthM.toFixed(0)} m</strong>
          </span>
          <span className="text-slate-400">
            最大水深 <strong className="text-sky-300">{data.maxDepthM.toFixed(2)} m</strong>
          </span>
          <span className="text-slate-400">
            峰值流速 <strong className="text-amber-300">{data.maxSpeedMs.toFixed(2)} m/s</strong>
          </span>
          <button
            type="button"
            onClick={onClose}
            title="关闭并清除剖面线"
            className="flex h-5 w-5 cursor-pointer items-center justify-center rounded-md text-slate-400 transition hover:bg-slate-800 hover:text-white"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Interactive SVG Cross-Section */}
      <div className="px-3 py-2">
        <svg
          viewBox={`0 0 ${svg.W} ${svg.H}`}
          className="h-[146px] w-full cursor-crosshair select-none"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * svg.W;
            const frac = (relX - svg.padL) / svg.plotW;
            const idx = Math.round(
              Math.max(0, Math.min(1, frac)) * (data.samples.length - 1),
            );
            setHoverIndex(idx);
          }}
          onMouseLeave={() => setHoverIndex(null)}
        >
          <defs>
            <linearGradient id="profileBedGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#334155" stopOpacity="0.92" />
              <stop offset="100%" stopColor="#0f172a" stopOpacity="0.98" />
            </linearGradient>
            <linearGradient id="profileWaterGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.82" />
              <stop offset="100%" stopColor="#0369a1" stopOpacity="0.48" />
            </linearGradient>
          </defs>

          {/* Horizontal Elevation Gridlines */}
          {svg.yTicks.map((val, idx) => {
            const y = svg.toY(val);
            return (
              <g key={idx}>
                <line
                  x1={svg.padL}
                  y1={y}
                  x2={svg.W - svg.padR}
                  y2={y}
                  stroke="#1e293b"
                  strokeWidth="0.9"
                />
                <text
                  x={svg.padL - 5}
                  y={y + 3}
                  textAnchor="end"
                  fill="#64748b"
                  fontSize="8.5"
                  fontFamily="monospace"
                >
                  {val.toFixed(0)}m
                </text>
              </g>
            );
          })}

          {/* Dynamic Blue Water Fill */}
          <path d={svg.waterFillPath} fill="url(#profileWaterGrad)" />

          {/* Terrain Bed Fill & Ridge Line */}
          <path d={svg.bedFillPath} fill="url(#profileBedGrad)" />
          <path d={svg.bedLinePath} fill="none" stroke="#94a3b8" strokeWidth="1.5" />

          {/* Floodwall Barriers along section */}
          {svg.wallBars.map((bar, i) => (
            <line
              key={i}
              x1={bar.x}
              y1={bar.yBot}
              x2={bar.x}
              y2={bar.yTop}
              stroke="#fbbf24"
              strokeWidth="4"
              strokeLinecap="butt"
            />
          ))}

          {/* Water Surface Line */}
          <path d={svg.waterLinePath} fill="none" stroke="#22d3ee" strokeWidth="1.8" />

          {/* Peak Flow Velocity Callout */}
          {svg.peakVelIdx >= 0 && (() => {
            const p = data.samples[svg.peakVelIdx];
            const px = svg.toX(p.distM);
            const py = svg.toY(p.waterSurfaceM);
            return (
              <g>
                <circle cx={px} cy={py} r="3.2" fill="#f59e0b" stroke="#fff" strokeWidth="1" />
                <text
                  x={Math.min(svg.W - 72, Math.max(svg.padL + 6, px + 6))}
                  y={Math.max(svg.padT + 10, py - 5)}
                  fill="#fcd34d"
                  fontSize="8.5"
                  fontFamily="monospace"
                >
                  v={p.speedMs.toFixed(2)}m/s
                </text>
              </g>
            );
          })()}

          {/* Interactive Hover Cursor */}
          {hovered && (() => {
            const hx = svg.toX(hovered.distM);
            const hyBed = svg.toY(hovered.bedElevM);
            const hyWat = svg.toY(hovered.waterSurfaceM);
            return (
              <g>
                <line
                  x1={hx}
                  y1={svg.padT}
                  x2={hx}
                  y2={svg.padT + svg.plotH}
                  stroke="#e879f9"
                  strokeWidth="1"
                  strokeDasharray="3 2"
                />
                <circle cx={hx} cy={hyBed} r="2.8" fill="#cbd5e1" />
                {hovered.waterDepthM > 0.01 && (
                  <circle cx={hx} cy={hyWat} r="3.2" fill="#22d3ee" stroke="#fff" strokeWidth="1" />
                )}
              </g>
            );
          })()}

          {/* X Axis Endpoints A -> B */}
          <text
            x={svg.padL}
            y={svg.H - 5}
            fill="#22d3ee"
            fontSize="8.5"
            fontFamily="monospace"
            fontWeight="bold"
          >
            A (0m)
          </text>
          <text
            x={svg.padL + svg.plotW * 0.5}
            y={svg.H - 5}
            textAnchor="middle"
            fill="#64748b"
            fontSize="8.5"
            fontFamily="monospace"
          >
            {(data.segment.lengthM * 0.5).toFixed(0)}m
          </text>
          <text
            x={svg.W - svg.padR}
            y={svg.H - 5}
            textAnchor="end"
            fill="#f472b6"
            fontSize="8.5"
            fontFamily="monospace"
            fontWeight="bold"
          >
            B ({data.segment.lengthM.toFixed(0)}m)
          </text>
        </svg>

        {/* Footer Readout Bar */}
        <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-slate-400">
          {hovered ? (
            <div className="flex flex-wrap items-center gap-3">
              <span>
                距离 <strong className="text-fuchsia-200">{hovered.distM.toFixed(1)} m</strong>
              </span>
              <span>
                地形 <strong className="text-slate-200">{hovered.bedElevM.toFixed(2)} m</strong>
              </span>
              <span>
                水深 <strong className="text-cyan-300">{hovered.waterDepthM.toFixed(3)} m</strong>
              </span>
              <span>
                水位 <strong className="text-sky-200">{hovered.waterSurfaceM.toFixed(2)} m</strong>
              </span>
              <span>
                流速 <strong className="text-amber-300">{hovered.speedMs.toFixed(2)} m/s</strong>
              </span>
              {hovered.wallHeightM > 0.1 && (
                <span className="text-amber-300">堤墙 +{hovered.wallHeightM.toFixed(1)}m</span>
              )}
            </div>
          ) : (
            <span>悬停剖面曲线查看逐点地形高程、实时水深与流速 · 图例：灰=地形 / 蓝=水体 / 黄=防洪墙</span>
          )}
        </div>
      </div>
    </section>
  );
}
