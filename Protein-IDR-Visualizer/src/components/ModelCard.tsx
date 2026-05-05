import React from 'react';
import type { ModelInfo } from '../utils/predictionApi.js';

interface Props {
  modelInfo: ModelInfo;
}

export const ModelCard: React.FC<Props> = ({ modelInfo }) => {
  const stats = [
    { label: 'Architecture', value: modelInfo.architecture },
    { label: 'Validation ROC-AUC', value: modelInfo.val_roc_auc.toFixed(3) },
    { label: 'Validation MCC', value: modelInfo.val_mcc.toFixed(3) },
    { label: 'Best epoch', value: modelInfo.checkpoint_epoch.toString() },
    { label: 'Inference device', value: modelInfo.device.toUpperCase() },
  ];
  return (
    <section className="bg-white rounded-2xl border border-slate-200 p-5 mt-6">
      <h2 className="text-sm font-semibold text-slate-900 mb-3 flex items-center gap-2">
        <span className="inline-block w-1.5 h-4 bg-indigo-500 rounded-full" />
        About the model
      </h2>
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        {stats.map((s) => (
          <div key={s.label} className="rounded-lg border border-slate-100 bg-slate-50/40 p-3">
            <p className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">
              {s.label}
            </p>
            <p className="text-sm font-semibold text-slate-900 mt-0.5 break-words">{s.value}</p>
          </div>
        ))}
      </div>
      <p className="text-xs text-slate-500 mt-3 leading-relaxed">
        The model was trained on a curated dataset of 230 proteins drawn from DisProt with a
        protein-level train/val/test split (170/30/30). On the held-out test set it achieves
        ROC-AUC <span className="font-semibold text-slate-900">0.86</span>, MCC{' '}
        <span className="font-semibold text-slate-900">0.47</span>, and F1{' '}
        <span className="font-semibold text-slate-900">0.52</span> on the disorder class —
        clearly above a logistic-regression baseline trained on the same features.
      </p>
    </section>
  );
};
