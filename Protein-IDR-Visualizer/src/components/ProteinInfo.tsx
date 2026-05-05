import React from 'react';
import type { ProteinData } from '../types.js';

interface ProteinInfoProps {
  protein: ProteinData;
}

export const ProteinInfo: React.FC<ProteinInfoProps> = ({ protein }) => {
  return (
    <div className="mb-4 pb-4 border-b border-gray-200">
      <h2 className="text-xl font-semibold text-gray-900">
        {protein.accession} - {protein.name}
      </h2>
      <p className="text-sm text-gray-600 mt-1">
        {protein.organism}
      </p>
      <p className="text-sm text-gray-600">
        Length: {protein.length} amino acids | IDR Regions: {protein.idrRegions.length}
      </p>
    </div>
  );
};
