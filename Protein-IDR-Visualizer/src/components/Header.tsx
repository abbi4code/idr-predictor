import React from 'react';
import { BackendStatus } from './BackendStatus.js';

const ProteinMark: React.FC = () => (
  <svg
    width="44"
    height="44"
    viewBox="0 0 44 44"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden
  >
    <defs>
      <linearGradient id="markGrad" x1="0" y1="0" x2="44" y2="44" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stopColor="#6366F1" />
        <stop offset="100%" stopColor="#F43F5E" />
      </linearGradient>
    </defs>

    <circle cx="22" cy="22" r="20" stroke="url(#markGrad)" strokeWidth="2" opacity="0.35" />

    <line x1="11" y1="14" x2="22" y2="22" stroke="url(#markGrad)" strokeWidth="1.5" />
    <line x1="22" y1="22" x2="33" y2="14" stroke="url(#markGrad)" strokeWidth="1.5" />
    <line x1="22" y1="22" x2="22" y2="33" stroke="url(#markGrad)" strokeWidth="1.5" />
    <line x1="11" y1="14" x2="14" y2="30" stroke="url(#markGrad)" strokeWidth="1" opacity="0.5" />

    <circle cx="11" cy="14" r="3.5" fill="#6366F1" />
    <circle cx="33" cy="14" r="3.5" fill="#F43F5E" />
    <circle cx="22" cy="22" r="4" fill="#FFFFFF" stroke="#1E293B" strokeWidth="1.5" />
    <circle cx="22" cy="33" r="3" fill="#F59E0B" />
    <circle cx="14" cy="30" r="2.5" fill="#10B981" />
  </svg>
);

export const Header: React.FC = () => {
  return (
    <header className="relative">

      <div className="max-w-6xl mx-auto px-6 pt-10 pb-10">
        <div className="relative rounded-3xl border border-white/60 bg-white/55 backdrop-blur-md shadow-[0_4px_30px_rgba(99,102,241,0.08)] px-6 sm:px-8 py-7 overflow-hidden">

          <div
            className="absolute inset-x-0 top-0 h-[3px]"
            style={{
              background:
                'linear-gradient(90deg, rgba(99,102,241,0.0), rgba(99,102,241,0.9), rgba(244,63,94,0.9), rgba(245,158,11,0.0))',
            }}
          />
          <div className="flex items-start justify-between gap-6 flex-wrap">
            <div className="flex items-start gap-4 flex-1 min-w-[280px]">
              <div className="hidden sm:flex items-center justify-center h-12 w-12 rounded-2xl bg-linear-to-br from-indigo-50 to-rose-50 border border-slate-200/70 shrink-0">
                <ProteinMark />
              </div>
              <div className="min-w-0">
                <p className="inline-flex items-center gap-2 text-[10px] uppercase tracking-[0.18em] text-indigo-700/80 font-bold mb-1.5">
                  <span className="inline-block w-1 h-1 rounded-full bg-indigo-500" />
                  B.Tech Final Year Project · NIT Durgapur
                </p>
                <h1 className="text-3xl sm:text-[2.6rem] font-bold tracking-tight leading-[1.1]">
                  <span className="bg-linear-to-r from-slate-900 via-indigo-800 to-slate-900 bg-clip-text text-transparent">
                    Intrinsically Disordered
                  </span>
                  <br />
                  <span className="text-slate-900">Region Predictor</span>
                </h1>
                <p className="mt-3 text-slate-600 max-w-2xl leading-relaxed text-[15px]">
                  Search any UniProt protein, see the curated disorder annotations and a
                  trained{' '}
                  <span className="font-semibold text-indigo-700">bidirectional LSTM</span>{' '}
                  model's per-residue predictions side by side.
                </p>
              </div>
            </div>
            <div className="flex flex-col items-end gap-2">
              <BackendStatus />
              <a
                href="https://rest.uniprot.org"
                target="_blank"
                rel="noopener noreferrer"
                className="text-[10px] uppercase tracking-wider text-slate-400 hover:text-slate-600 font-semibold"
              >
                Data: UniProt REST · Model: BiLSTM
              </a>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};
