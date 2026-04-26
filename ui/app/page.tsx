"use client";

import { useState, useMemo } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type ECGResponse = {
  arrhythmias: Record<string, number>;
  alerts: string[];
  disclaimer: string;
};

const LABELS = ["normal", "afib", "pvc", "bradycardia", "tachycardia", "av_block"];

function makeSampleECG(scenario: "normal" | "fast" | "irregular"): number[] {
  const fs = 100;
  const n = 1000;
  const baseHR = scenario === "fast" ? 130 : 72;
  const rrSamples = Math.round((60 / baseHR) * fs);
  const irregular = scenario === "irregular";
  const sig: number[] = new Array(n).fill(0);
  let pos = 20;
  let rng = 12345;
  function rand() {
    rng = (rng * 1664525 + 1013904223) % 4294967296;
    return rng / 4294967296;
  }
  while (pos + 50 < n) {
    for (let t = 0; t < 50; t++) {
      const r = Math.exp(-((t - 25) * (t - 25)) / 1.5);
      const tw = 0.25 * Math.exp(-((t - 40) * (t - 40)) / 12.0);
      sig[pos + t] += r + tw;
    }
    const jitter = irregular ? Math.round((rand() - 0.5) * rrSamples * 0.6) : 0;
    pos += rrSamples + jitter;
  }
  for (let i = 0; i < n; i++) sig[i] += (rand() - 0.5) * 0.05;
  return sig;
}

function colourFor(prob: number) {
  if (prob < 0.10) return "bg-emerald-100 text-emerald-800 border-emerald-300";
  if (prob < 0.25) return "bg-lime-100 text-lime-800 border-lime-300";
  if (prob < 0.50) return "bg-amber-100 text-amber-800 border-amber-300";
  if (prob < 0.75) return "bg-orange-100 text-orange-800 border-orange-300";
  return "bg-red-100 text-red-800 border-red-300";
}

export default function Home() {
  const [scenario, setScenario] = useState<"normal" | "fast" | "irregular">("normal");
  const [pred, setPred] = useState<ECGResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const signal = useMemo(() => makeSampleECG(scenario), [scenario]);

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/classify_ecg`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ signal }),
    });
    setPred(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-3xl mx-auto">
      <h1 className="text-3xl font-bold">Wearable Arrhythmia Demo</h1>
      <p className="opacity-70 mb-6">
        10-second synthetic ECG -- multi-label arrhythmia probabilities + alerts.
        Research demo only.
      </p>

      <div className="rounded-2xl border p-4 mb-4">
        <div className="text-xs uppercase opacity-60 mb-2">Sample scenario</div>
        <div className="flex gap-2">
          {(["normal", "fast", "irregular"] as const).map((s) => (
            <button
              key={s}
              onClick={() => setScenario(s)}
              className={`rounded-full px-3 py-1 text-sm border ${scenario === s ? "bg-black text-white" : ""}`}
            >
              {s}
            </button>
          ))}
        </div>
      </div>

      <div className="rounded-2xl border p-4 mb-4">
        <div className="text-xs uppercase opacity-60 mb-2">ECG signal viewer (10 s @ 100 Hz)</div>
        <ECGSparkline values={signal} />
      </div>

      <button
        onClick={run}
        disabled={loading}
        className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Classifying..." : "Classify ECG"}
      </button>

      {pred && (
        <>
          <div className="mt-8 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-2">Per-class probability</div>
            <div className="grid grid-cols-2 gap-3">
              {LABELS.map((lab) => (
                <div key={lab} className={`rounded-xl border p-3 ${colourFor(pred.arrhythmias[lab] ?? 0)}`}>
                  <div className="text-xs opacity-70">{lab}</div>
                  <div className="text-xl font-semibold">
                    {((pred.arrhythmias[lab] ?? 0) * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-2">Alerts</div>
            <div className="flex flex-wrap gap-2">
              {pred.alerts.map((a, i) => (
                <span key={i} className="rounded-full px-3 py-1 text-sm bg-red-100 text-red-800 border border-red-300">
                  {a}
                </span>
              ))}
            </div>
          </div>

          <div className="mt-6 rounded-xl border-2 border-amber-400 bg-amber-50 text-amber-900 p-4">
            <strong>Disclaimer:</strong> {pred.disclaimer}
          </div>
        </>
      )}
    </main>
  );
}

function ECGSparkline({ values }: { values: number[] }) {
  const w = 800;
  const h = 120;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const step = w / Math.max(values.length - 1, 1);
  const points = values
    .map((v, i) => {
      const x = i * step;
      const y = h - ((v - min) / span) * h;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-32 bg-white">
      <polyline points={points} fill="none" stroke="#333" strokeWidth="1" />
    </svg>
  );
}
