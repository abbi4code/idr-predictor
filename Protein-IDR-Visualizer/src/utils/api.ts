import axios from 'axios';
import type { ProteinData, IDRRegion } from '../types.js';

const API_URL = 'https://rest.uniprot.org/uniprotkb';

interface UniProtResponse {
  primaryAccession: string;
  proteinDescription?: {
    recommendedName?: {
      fullName?: {
        value: string;
      };
    };
  };
  organism?: {
    scientificName: string;
  };
  sequence: {
    value: string;
    length: number;
  };
  features?: Array<{
    type: string;
    description?: string;
    location: {
      start: {
        value: number;
      };
      end: {
        value: number;
      };
    };
    evidences?: Array<{
      source?: string;
    }>;
  }>;
}

export const fetchProteinData = async (proteinId: string): Promise<ProteinData> => {
  try {
    const response = await axios.get<UniProtResponse>(`${API_URL}/${proteinId}.json`);
    const rawData = response.data;

    const idrRegions: IDRRegion[] = rawData.features
      ? rawData.features
          .filter(
            (feature) =>
              feature.type === 'Region' &&
              feature.description &&
              feature.description.toLowerCase().includes('disorder')
          )

          .map((feature) => ({
            start: feature.location.start.value - 1,
            end: feature.location.end.value - 1,
            source: feature.evidences?.[0]?.source,
          }))
      : [];

    const parsedProtein: ProteinData = {
      accession: rawData.primaryAccession,
      name:
        rawData.proteinDescription?.recommendedName?.fullName?.value ?? 'Unknown protein',
      organism: rawData.organism?.scientificName ?? 'Unknown organism',
      sequence: rawData.sequence.value,
      length: rawData.sequence.length,
      idrRegions,
      hasIdr: idrRegions.length > 0,
    };

    return parsedProtein;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      if (error.response?.status === 404) {
        throw new Error(`Protein ID "${proteinId}" not found in UniProt database`);
      }
      throw new Error(`Failed to fetch protein data: ${error.message}`);
    }
    throw new Error('An unexpected error occurred while fetching protein data');
  }
};
