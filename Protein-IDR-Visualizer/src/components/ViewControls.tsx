import React from 'react';
import type { ViewMode } from '../types.js';

interface Props {
  mode: ViewMode;
  onModeChange: (m: ViewMode) => void;
  threshold: number;
  onThresholdChange: (t: number) => void;
  predictionAvailable: boolean;
}

const MODES: { id: ViewMode; label: string }[] = [
  { id: 'uniprot', label: 'UniProt only' },
  { id: 'model', label: 'Model only' },
  { id: 'side-by-side', label: 'Side-by-side' },
];

export const ViewControls: React.FC<Props> = ({
  mode,
  onModeChange,
  threshold,
  onThresholdChange,
  predictionAvailable,
}) => {
  return (
    <div className="bg-white rounded-xl border border-slate-200 px-4 py-3 mb-4 flex flex-col md:flex-row md:items-center gap-4 md:gap-8">

      <div className="flex items-center gap-3">
        <span className="text-xs uppercase tracking-wider text-slate-500 font-semibold">
          View
        </span>
        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
          {MODES.map((m) => {
            const isModelMode = m.id !== 'uniprot';
            const disabled = isModelMode && !predictionAvailable;
            const active = mode === m.id;
            return (
              <button
                key={m.id}
                disabled={disabled}
                onClick={() => onModeChange(m.id)}
                className={[
                  'px-3 py-1.5 text-xs font-medium rounded-md transition',
                  active
                    ? 'bg-white shadow-sm text-indigo-700'
                    : 'text-slate-600 hover:text-slate-900',
                  disabled ? 'opacity-50 cursor-not-allowed hover:text-slate-600' : '',
                ].join(' ')}
                title={disabled ? 'Model server is offline' : undefined}
              >
                {m.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex items-center gap-3 flex-1 min-w-[260px]">
        <span className="text-xs uppercase tracking-wider text-slate-500 font-semibold whitespace-nowrap">
          Threshold
        </span>
        <input
          type="range"
          min={0.1}
          max={0.9}
          step={0.05}
          value={threshold}
          disabled={!predictionAvailable}
          onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
          className="flex-1 accent-indigo-600 disabled:opacity-50"
        />
        <span className="font-mono font-semibold text-slate-900 tabular-nums w-12 text-right">
          {threshold.toFixed(2)}
        </span>
      </div>
    </div>
  );
};
