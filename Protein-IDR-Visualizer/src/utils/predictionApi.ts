
import axios from 'axios';

export const PREDICTION_API_URL =
  import.meta.env.VITE_PREDICTION_API_URL ?? 'http://localhost:8000';

export interface ModelInfo {
  architecture: string;
  checkpoint_epoch: number;
  val_roc_auc: number;
  val_mcc: number;
  device: string;
  threshold_used: number;
}

export interface PredictionData {
  sequence_length: number;
  predictions: number[];
  binary: number[];
  threshold: number;
  pct_disordered: number;
  model_info: ModelInfo;
}

export interface BackendHealth {
  status: 'ok' | 'model_not_loaded' | 'unreachable';
  device?: string;
  checkpoint_epoch?: number;
}

export async function checkBackend(): Promise<BackendHealth> {
  try {
    const res = await axios.get(`${PREDICTION_API_URL}/health`, { timeout: 2000 });
    return res.data;
  } catch {
    return { status: 'unreachable' };
  }
}

export async function fetchPrediction(
  sequence: string,
  threshold = 0.5,
): Promise<PredictionData> {
  try {
    const res = await axios.post<PredictionData>(
      `${PREDICTION_API_URL}/predict`,
      { sequence, threshold },
      { timeout: 30000 },
    );
    return res.data;
  } catch (error) {
    if (axios.isAxiosError(error)) {
      if (error.code === 'ERR_NETWORK') {
        throw new Error(
          'Cannot reach the model server. Start it with: uvicorn backend.main:app --port 8000',
        );
      }
      const detail = (error.response?.data as { detail?: string })?.detail;
      throw new Error(detail ?? `Prediction failed: ${error.message}`);
    }
    throw new Error('Unexpected error while predicting');
  }
}
