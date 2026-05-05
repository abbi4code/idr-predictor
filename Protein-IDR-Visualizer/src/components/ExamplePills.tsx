import React from 'react';

interface Props {
  onPick: (id: string) => void;
  disabled?: boolean;
}

const EXAMPLES = [
  { id: 'P04637', note: 'p53 · the textbook IDR' },
  { id: 'P0DTC2', note: 'SARS-CoV-2 spike' },
  { id: 'P10636', note: 'Tau (Alzheimer\'s)' },
  { id: 'P37840', note: 'α-synuclein' },
  { id: 'P03265', note: 'Adenovirus DBP' },
];

export const ExamplePills: React.FC<Props> = ({ onPick, disabled }) => {
  return (
    <div className="flex flex-wrap items-center gap-2 mt-3">
      <span className="text-xs uppercase tracking-wider text-slate-500 font-semibold">
        Try
      </span>
      {EXAMPLES.map((e) => (
        <button
          key={e.id}
          disabled={disabled}
          onClick={() => onPick(e.id)}
          className="group inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-white border border-slate-200 hover:border-indigo-300 hover:bg-indigo-50 disabled:opacity-50 disabled:cursor-not-allowed transition text-xs"
          title={e.note}
        >
          <span className="font-mono font-semibold text-indigo-700 group-hover:text-indigo-800">
            {e.id}
          </span>
          <span className="text-slate-500 hidden sm:inline">{e.note}</span>
        </button>
      ))}
    </div>
  );
};
