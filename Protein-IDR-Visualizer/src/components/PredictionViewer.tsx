import React from 'react';
import type { PredictionData } from '../utils/predictionApi.js';

interface Props {
  sequence: string;
  prediction: PredictionData;
  threshold: number;
}

function probColour(p: number, threshold: number): string {
  const clamped = Math.max(0, Math.min(1, p));
  if (clamped < threshold) {

    return `rgba(245, 158, 11, ${0.05 + 0.15 * (clamped / threshold)})`;
  }

  const t = (clamped - threshold) / Math.max(1 - threshold, 0.001);
  const r = Math.round(245 - 25 * t);
  const g = Math.round(158 - 120 * t);
  const b = Math.round(11 + 27 * t);
  const a = 0.65 + 0.3 * t;
  return `rgba(${r}, ${g}, ${b}, ${a})`;
}

const HeatmapStrip: React.FC<{ probs: number[]; threshold: number }> = ({
  probs,
  threshold,
}) => {
  return (
    <div className="rounded-md overflow-hidden border border-slate-200 bg-slate-50">
      <div className="flex h-8" style={{ width: '100%' }}>
        {probs.map((p, i) => (
          <div
            key={i}
            className="flex-1 min-w-0"
            style={{ backgroundColor: probColour(p, threshold) }}
            title={`Position ${i + 1}: ${p.toFixed(3)}`}
          />
        ))}
      </div>
    </div>
  );
};

const Ruler: React.FC<{ length: number }> = ({ length }) => {
  const ticks: number[] = [];
  for (let i = 0; i < length; i += 50) ticks.push(i);
  return (
    <div className="relative h-4 mt-1 text-[10px] font-mono text-slate-400">
      {ticks.map((t) => (
        <span
          key={t}
          className="absolute"
          style={{ left: `${(100 * t) / length}%` }}
        >
          {t + 1}
        </span>
      ))}
    </div>
  );
};

export const PredictionViewer: React.FC<Props> = ({ sequence, prediction, threshold }) => {

  const binary = prediction.predictions.map((p) => (p >= threshold ? 1 : 0));
  const pct = (100 * binary.reduce((s, b) => s + b, 0)) / Math.max(binary.length, 1);
  const aboveCount = binary.reduce((s, b) => s + b, 0);
  const maxProb = Math.max(...prediction.predictions);
  const noneAbove = aboveCount === 0;

  return (
    <div className="rounded-2xl border border-slate-200 bg-linear-to-br from-amber-50/30 to-white p-5">
      <div className="flex items-baseline justify-between mb-3 gap-2 flex-wrap">
        <h3 className="text-base font-semibold text-slate-900 flex items-center gap-2">
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{ backgroundColor: 'rgb(220, 38, 38)' }}
          />
          Model prediction
          <span className="text-xs text-slate-500 font-normal">BiLSTM · 2 layers · ~554k params</span>
        </h3>
        <p className="text-xs text-slate-600">
          <span className="font-semibold text-slate-900">{pct.toFixed(1)}%</span> predicted
          disordered at threshold{' '}
          <span className="font-mono font-semibold">{threshold.toFixed(2)}</span>
        </p>
      </div>

      {noneAbove && (
        <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-amber-800 flex items-center justify-between gap-3 flex-wrap">
          <span>
            No residues exceed threshold <span className="font-mono font-semibold">{threshold.toFixed(2)}</span>.
            Highest predicted probability for this protein is{' '}
            <span className="font-mono font-semibold">{maxProb.toFixed(3)}</span>.
          </span>
          <span className="italic text-amber-700">
            ↓ Lower the threshold to see the model's top predictions.
          </span>
        </div>
      )}

      <HeatmapStrip probs={prediction.predictions} threshold={threshold} />
      <Ruler length={prediction.predictions.length} />

      <div className="mt-4 bg-white rounded-md border border-slate-200 overflow-x-auto">
        <div className="font-mono text-sm leading-relaxed break-all p-3">
          {sequence.split('').map((char, i) => {
            const p = prediction.predictions[i];
            const above = p >= threshold;
            return (
              <span
                key={i}
                className={
                  above
                    ? 'font-semibold text-rose-700'
                    : 'text-slate-700'
                }
                style={{
                  backgroundColor: probColour(p, threshold),
                  paddingTop: 1,
                  paddingBottom: 1,
                }}
                title={`Position ${i + 1}: ${char} · prob ${p.toFixed(3)} · ${above ? 'disordered' : 'ordered'}`}
              >
                {char}
              </span>
            );
          })}
        </div>
      </div>

      <div className="mt-3 flex items-center gap-3 text-[11px] text-slate-500">
        <span>0.0</span>
        <div
          className="h-2 flex-1 rounded-full"
          style={{
            background:
              'linear-gradient(to right, rgba(245,158,11,0.05), rgba(245,158,11,0.4), rgba(220,38,38,0.9))',
          }}
        />
        <span>1.0</span>
        <span className="ml-2 italic">disorder probability</span>
      </div>
    </div>
  );
};
