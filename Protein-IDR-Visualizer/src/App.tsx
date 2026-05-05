import { useEffect, useRef, useState } from 'react';
import type { ProteinData, ViewMode } from './types.js';
import { fetchProteinData } from './utils/api.js';
import { fetchPrediction, type PredictionData } from './utils/predictionApi.js';
import { Header } from './components/Header.js';
import { BackgroundDecor } from './components/BackgroundDecor.js';
import { ProteinSearchInput } from './components/ProteinSearchInput.js';
import { ExamplePills } from './components/ExamplePills.js';
import { ErrorMessage } from './components/ErrorMessage.js';
import { ProteinInfo } from './components/ProteinInfo.js';
import { StatsBar } from './components/StatsBar.js';
import { ViewControls } from './components/ViewControls.js';
import { SequenceViewer } from './components/SequenceViewer.js';
import { PredictionViewer } from './components/PredictionViewer.js';
import { Legend } from './components/Legend.js';
import { IDRRegionDetails } from './components/IDRRegionDetails.js';
import { ModelCard } from './components/ModelCard.js';
import { EmptyState } from './components/EmptyState.js';

function App() {
  const [proteinId, setProteinId] = useState('');
  const [protein, setProtein] = useState<ProteinData | null>(null);
  const [prediction, setPrediction] = useState<PredictionData | null>(null);
  const [error, setError] = useState('');
  const [predictionWarning, setPredictionWarning] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>('side-by-side');
  const [threshold, setThreshold] = useState(0.5);

  const resultsRef = useRef<HTMLDivElement | null>(null);

  const handleFetch = async (rawId?: string) => {
    const id = (rawId ?? proteinId).trim().toUpperCase();
    if (!id) {
      setError('Please enter a UniProt ID');
      setProtein(null);
      setPrediction(null);
      return;
    }
    setError('');
    setPredictionWarning('');
    setIsLoading(true);
    setPredictionLoading(true);
    setProtein(null);
    setPrediction(null);

    try {
      const proteinPromise = fetchProteinData(id);

      const proteinData = await proteinPromise;
      setProtein(proteinData);
      setIsLoading(false);

      try {
        const pred = await fetchPrediction(proteinData.sequence, threshold);
        setPrediction(pred);
      } catch (e) {
        setPredictionWarning(
          e instanceof Error ? e.message : 'Failed to fetch model predictions',
        );
      } finally {
        setPredictionLoading(false);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An unexpected error occurred');
      setProtein(null);
      setPrediction(null);
      setIsLoading(false);
      setPredictionLoading(false);
    }
  };

  useEffect(() => {
    if (protein && resultsRef.current) {
      resultsRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [protein]);

  return (
    <div className="min-h-screen relative">
      <BackgroundDecor />
      <Header />

      <main className="max-w-6xl mx-auto px-6 pb-16">

        <section className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 mb-6">
          <ProteinSearchInput
            proteinId={proteinId}
            setProteinId={setProteinId}
            onFetch={() => handleFetch()}
            isLoading={isLoading}
          />
          <ExamplePills
            disabled={isLoading}
            onPick={(id) => {
              setProteinId(id);
              handleFetch(id);
            }}
          />
        </section>

        {error && <ErrorMessage message={error} />}

        {isLoading && (
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-12 text-center">
            <div className="text-indigo-600 mb-3">
              <svg
                className="animate-spin h-10 w-10 mx-auto"
                xmlns="http://www.w3.org/2000/svg"
                fill="none"
                viewBox="0 0 24 24"
              >
                <circle
                  className="opacity-25"
                  cx="12"
                  cy="12"
                  r="10"
                  stroke="currentColor"
                  strokeWidth="4"
                />
                <path
                  className="opacity-75"
                  fill="currentColor"
                  d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                />
              </svg>
            </div>
            <p className="text-slate-600 text-sm">Fetching protein data from UniProt…</p>
          </div>
        )}

        {!protein && !error && !isLoading && <EmptyState />}

        {protein && (
          <section ref={resultsRef} className="space-y-4">

            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5">
              <ProteinInfo protein={protein} />
              <div className="mt-4">
                <StatsBar protein={protein} prediction={prediction} />
              </div>
            </div>

            <ViewControls
              mode={viewMode}
              onModeChange={setViewMode}
              threshold={threshold}
              onThresholdChange={setThreshold}
              predictionAvailable={prediction !== null}
            />

            {(viewMode === 'uniprot' || viewMode === 'side-by-side') && (
              <div className="rounded-2xl border border-slate-200 bg-linear-to-br from-rose-50/30 to-white p-5">
                <div className="flex items-baseline justify-between mb-3 gap-2 flex-wrap">
                  <h3 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                    <span className="inline-block h-2 w-2 rounded-full bg-rose-500" />
                    UniProt annotation
                    <span className="text-xs text-slate-500 font-normal">
                      curated disorder regions
                    </span>
                  </h3>
                  <p className="text-xs text-slate-600">
                    <span className="font-semibold text-slate-900">
                      {protein.idrRegions.length}
                    </span>{' '}
                    annotated region{protein.idrRegions.length === 1 ? '' : 's'}
                  </p>
                </div>
                <SequenceViewer
                  sequence={protein.sequence}
                  idrRegions={protein.idrRegions}
                />
              </div>
            )}

            {(viewMode === 'model' || viewMode === 'side-by-side') && (
              <>
                {predictionLoading && (
                  <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-8 text-center">
                    <div className="text-amber-600 mb-3">
                      <svg
                        className="animate-spin h-8 w-8 mx-auto"
                        xmlns="http://www.w3.org/2000/svg"
                        fill="none"
                        viewBox="0 0 24 24"
                      >
                        <circle
                          className="opacity-25"
                          cx="12"
                          cy="12"
                          r="10"
                          stroke="currentColor"
                          strokeWidth="4"
                        />
                        <path
                          className="opacity-75"
                          fill="currentColor"
                          d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                        />
                      </svg>
                    </div>
                    <p className="text-slate-600 text-sm">Running model inference…</p>
                  </div>
                )}

                {!predictionLoading && prediction && (
                  <PredictionViewer
                    sequence={protein.sequence}
                    prediction={prediction}
                    threshold={threshold}
                  />
                )}

                {!predictionLoading && !prediction && predictionWarning && (
                  <div className="rounded-2xl border border-amber-200 bg-amber-50/60 p-4">
                    <p className="text-sm text-amber-800">
                      <span className="font-semibold">Model unavailable:</span>{' '}
                      {predictionWarning}
                    </p>
                  </div>
                )}
              </>
            )}

            <Legend />
            <IDRRegionDetails idrRegions={protein.idrRegions} />
            {prediction && <ModelCard modelInfo={prediction.model_info} />}
          </section>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-6xl mx-auto px-6 py-6 text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2">
          <p>
            Computational Prediction of Intrinsically Disordered Regions Using a Bidirectional LSTM
          </p>
          <p>
            <span className="font-semibold text-slate-700">Abhishek Raj</span> · 22BT8031 · Dr. Amita Barik · NIT Durgapur
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
