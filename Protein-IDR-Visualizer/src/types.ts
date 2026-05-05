export type IDRRegion = {
  start: number;
  end: number;
  source?: string;
};

export type ProteinData = {
  accession: string;
  name: string;
  organism: string;
  sequence: string;
  length: number;
  idrRegions: IDRRegion[];
  hasIdr: boolean;
};

export type ViewMode = 'uniprot' | 'model' | 'side-by-side';
