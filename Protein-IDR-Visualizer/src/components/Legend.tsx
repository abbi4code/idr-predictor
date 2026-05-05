import React from 'react';

export const Legend: React.FC = () => {
  return (
    <div className="rounded-xl border border-slate-200 bg-slate-50/50 p-4">
      <h3 className="text-sm font-semibold text-slate-900 mb-3">Legend</h3>
      <div className="grid sm:grid-cols-2 gap-3 text-sm">

        <div>
          <p className="text-xs uppercase tracking-wider text-slate-500 font-semibold mb-2">
            UniProt annotation track
          </p>
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="font-mono font-semibold text-rose-600">Coloured letters</span>
              <span className="text-slate-600">= curated disordered region</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="font-mono text-slate-700">Black letters</span>
              <span className="text-slate-600">= ordered / structured</span>
            </div>
          </div>
        </div>

        <div>
          <p className="text-xs uppercase tracking-wider text-slate-500 font-semibold mb-2">
            Model prediction track
          </p>
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span
                className="inline-block h-3 w-12 rounded-sm"
                style={{
                  background:
                    'linear-gradient(to right, rgba(245,158,11,0.1), rgba(245,158,11,0.4), rgba(220,38,38,0.9))',
                }}
              />
              <span className="text-slate-600">low → high probability</span>
            </div>
            <div className="text-xs text-slate-500">
              Hover any residue to see its exact predicted probability. Drag the threshold
              slider to dynamically reclassify ordered/disordered without re-fetching.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
