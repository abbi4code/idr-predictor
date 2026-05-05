import React from 'react';

export const BackgroundDecor: React.FC = () => {
  return (
    <div
      aria-hidden
      className="fixed inset-0 -z-10 overflow-hidden pointer-events-none"
    >

      <div
        className="absolute -top-32 -right-32 w-[42rem] h-[42rem] rounded-full opacity-30 blur-[120px]"
        style={{
          background:
            'radial-gradient(circle at 30% 30%, rgba(251,191,36,0.55), rgba(244,63,94,0.18) 60%, transparent 80%)',
        }}
      />

      <div
        className="absolute -bottom-40 -left-40 w-[48rem] h-[48rem] rounded-full opacity-30 blur-[140px]"
        style={{
          background:
            'radial-gradient(circle at 30% 70%, rgba(99,102,241,0.55), rgba(56,189,248,0.18) 60%, transparent 80%)',
        }}
      />

      <div
        className="absolute inset-0 opacity-[0.05]"
        style={{
          backgroundImage:
            'radial-gradient(circle at 1px 1px, rgb(15 23 42) 1px, transparent 0)',
          backgroundSize: '28px 28px',
        }}
      />

      <div
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse at center, transparent 60%, rgba(255,255,255,0.55) 100%)',
        }}
      />
    </div>
  );
};
