import React, { useEffect, useState } from 'react';
import { checkBackend } from '../utils/predictionApi.js';

type Status = 'checking' | 'ok' | 'unreachable' | 'model_not_loaded';

export const BackendStatus: React.FC = () => {
  const [status, setStatus] = useState<Status>('checking');
  const [device, setDevice] = useState<string | undefined>();

  const refresh = async () => {
    setStatus('checking');
    const h = await checkBackend();
    setStatus(h.status);
    setDevice(h.device);
  };

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 30_000);
    return () => clearInterval(t);
  }, []);

  const palette: Record<Status, { dot: string; label: string; bg: string; text: string }> = {
    checking: { dot: 'bg-slate-300', label: 'Checking…', bg: 'bg-slate-50', text: 'text-slate-600' },
    ok: { dot: 'bg-emerald-500', label: 'Model server online', bg: 'bg-emerald-50', text: 'text-emerald-700' },
    unreachable: { dot: 'bg-amber-500', label: 'Model server offline', bg: 'bg-amber-50', text: 'text-amber-700' },
    model_not_loaded: { dot: 'bg-amber-500', label: 'Model not loaded', bg: 'bg-amber-50', text: 'text-amber-700' },
  };
  const p = palette[status];

  return (
    <button
      onClick={refresh}
      title={status === 'ok' ? `Device: ${device ?? 'unknown'}` : 'Click to retry'}
      className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-slate-200 ${p.bg} ${p.text} text-xs font-medium transition hover:scale-[1.02]`}
    >
      <span className={`relative flex h-2 w-2`}>
        <span className={`absolute inline-flex h-full w-full rounded-full opacity-60 ${p.dot} ${status === 'ok' ? 'animate-ping' : ''}`} />
        <span className={`relative inline-flex rounded-full h-2 w-2 ${p.dot}`} />
      </span>
      {p.label}
    </button>
  );
};
