import React from 'react';

export const EmptyState: React.FC = () => {
  return (
    <div className="bg-white rounded-lg shadow p-8 text-center">
      <div className="text-gray-400 mb-3">
        <svg
          className="w-16 h-16 mx-auto"
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeWidth={2}
            d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
          />
        </svg>
      </div>
      <p className="text-gray-600">
        Enter a protein ID above to visualize its disordered regions
      </p>
    </div>
  );
};
