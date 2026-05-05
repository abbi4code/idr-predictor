import React from 'react';

interface ProteinSearchInputProps {
  proteinId: string;
  setProteinId: (id: string) => void;
  onFetch: () => void;
  isLoading?: boolean;
}

export const ProteinSearchInput: React.FC<ProteinSearchInputProps> = ({
  proteinId,
  setProteinId,
  onFetch,
  isLoading = false
}) => {
  const handleKeyPress = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !isLoading) {
      onFetch();
    }
  };

  return (
    <div className="bg-white rounded-lg shadow p-6 mb-6">
      <div className="flex gap-3">
        <input
          type="text"
          value={proteinId}
          onChange={(e) => setProteinId(e.target.value)}
          onKeyPress={handleKeyPress}
          placeholder="Enter UniProt ID (e.g., P69905)"
          disabled={isLoading}
          className="flex-1 px-4 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500 disabled:bg-gray-100 disabled:cursor-not-allowed"
        />
        <button
          onClick={onFetch}
          disabled={isLoading}
          className="px-6 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors font-medium disabled:bg-gray-400 disabled:cursor-not-allowed"
        >
          {isLoading ? 'Fetching...' : 'Fetch Protein'}
        </button>
      </div>
    </div>
  );
};
