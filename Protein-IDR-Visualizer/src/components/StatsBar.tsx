import React from 'react';
import type { ProteinData } from '../types.js';
import type { PredictionData } from '../utils/predictionApi.js';

interface Props {
  protein: ProteinData;
  prediction: PredictionData | null;
}

function StatCard({
  label,
  value,
  caption,
  tone = 'slate',
}: {
  label: string;
  value: React.ReactNode;
  caption?: string;
  tone?: 'slate' | 'rose' | 'amber' | 'emerald';
}) {
  const toneClasses: Record<string, string> = {
    slate: 'text-slate-900 border-slate-200 bg-white',
    rose: 'text-rose-700 border-rose-200 bg-rose-50/40',
    amber: 'text-amber-700 border-amber-200 bg-amber-50/40',
    emerald: 'text-emerald-700 border-emerald-200 bg-emerald-50/40',
  };
  return (
    <div className={`rounded-xl border px-4 py-3 ${toneClasses[tone]}`}>
      <p className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
        {label}
      </p>
      <p className="text-2xl font-bold mt-0.5 leading-tight">{value}</p>
      {caption && <p className="text-xs text-slate-500 mt-0.5">{caption}</p>}
    </div>
  );
}

export const StatsBar: React.FC<Props> = ({ protein, prediction }) => {

  const uniprotDisorderResidues = protein.idrRegions.reduce(
    (sum, r) => sum + (r.end - r.start + 1),
    0,
  );
  const uniprotPct = protein.length
    ? ((100 * uniprotDisorderResidues) / protein.length).toFixed(1)
    : '0.0';

  let agreementText: string | null = null;
  if (prediction && uniprotDisorderResidues > 0) {
    const isDis = new Array(protein.length).fill(false);
    for (const r of protein.idrRegions) {
      for (let i = r.start; i <= r.end; i++) isDis[i] = true;
    }
    let overlap = 0;
    for (let i = 0; i < protein.length; i++) {
      if (isDis[i] && prediction.binary[i] === 1) overlap += 1;
    }
    const pct = (100 * overlap) / uniprotDisorderResidues;
    agreementText = `${pct.toFixed(0)}%`;
  }

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
      <StatCard
        label="Length"
        value={protein.length.toLocaleString()}
        caption="residues"
      />
      <StatCard
        label="UniProt IDRs"
        value={protein.idrRegions.length}
        caption={`~${uniprotPct}% of sequence`}
        tone={protein.hasIdr ? 'rose' : 'slate'}
      />
      {prediction && (
        <StatCard
          label="Model predicts"
          value={`${prediction.pct_disordered.toFixed(1)}%`}
          caption={`@ threshold ${prediction.threshold.toFixed(2)}`}
          tone="amber"
        />
      )}
      {agreementText && (
        <StatCard
          label="Agreement"
          value={agreementText}
          caption="of UniProt IDRs caught"
          tone="emerald"
        />
      )}
    </div>
  );
};
