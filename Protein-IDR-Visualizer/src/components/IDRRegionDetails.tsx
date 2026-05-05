import React from 'react';
import type { IDRRegion } from '../types.js';

interface IDRRegionDetailsProps {
  idrRegions: IDRRegion[];
}

const IDR_COLORS = [
  'border-red-600',      'bg-red-50',
  'border-blue-600',     'bg-blue-50',
  'border-green-600',    'bg-green-50',
  'border-purple-600',   'bg-purple-50',
  'border-orange-600',   'bg-orange-50',
  'border-pink-600',     'bg-pink-50',
  'border-indigo-600',   'bg-indigo-50',
  'border-teal-600',     'bg-teal-50',
  'border-rose-600',     'bg-rose-50',
  'border-cyan-600',     'bg-cyan-50',
];

export const IDRRegionDetails: React.FC<IDRRegionDetailsProps> = ({ idrRegions }) => {
  if (idrRegions.length === 0) {
    return (
      <div className="mt-6">
        <h3 className="text-lg font-medium text-gray-900 mb-3">IDR Region Details</h3>
        <div className="bg-gray-50 px-4 py-3 rounded border border-gray-200 text-center">
          <p className="text-sm text-gray-600">
            ✓ No IDR regions found - This protein is fully structured
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="mt-6">
      <h3 className="text-lg font-medium text-gray-900 mb-3">IDR Region Details</h3>
      <div className="grid gap-2">
        {idrRegions.map((region, index) => {
          const colorIndex = (index % 10) * 2;
          const borderColor = IDR_COLORS[colorIndex];
          const bgColor = IDR_COLORS[colorIndex + 1];

          return (
            <div
              key={index}
              className={`${bgColor} px-4 py-2 rounded border-l-4 ${borderColor}`}
            >
              <span className="text-sm text-gray-700">
                <span className="font-semibold">Region {index + 1}:</span> Position{' '}
                {region.start + 1} to {region.end + 1} ({region.end - region.start + 1}{' '}
                residues)
                {region.source && (
                  <span className="text-gray-500 ml-2">• Source: {region.source}</span>
                )}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
