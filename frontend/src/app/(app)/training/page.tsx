"use client";

import React, { useEffect, useState } from "react";
import { BrainCircuit, Play, Square } from "lucide-react";

import { MetricsChart } from "@/components/training/MetricsChart";
import { api, DatasetDTO, HealthInfo, TrainedModelDTO, WS_BASE } from "@/lib/api";

export default function TrainingPage() {
  const [datasets, setDatasets] = useState<DatasetDTO[]>([]);
  const [models, setModels] = useState<TrainedModelDTO[]>([]);
  const [selectedRun, setSelectedRun] = useState<TrainedModelDTO | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);

  const [name, setName] = useState("Corridor-CNN-v1");
  const [architecture, setArchitecture] = useState<"voxel_unet" | "pointnet2">("voxel_unet");
  const [datasetId, setDatasetId] = useState("");
  const [epochs, setEpochs] = useState(8);
  const [batchSize, setBatchSize] = useState(4);
  const [learningRate, setLearningRate] = useState(0.002);
  const [numPoints, setNumPoints] = useState(2048);
  const [augmentation, setAugmentation] = useState(true);
  const [submitting, setSubmitting] = useState(false);

  const refresh = async () => {
    const [ds, ms, h] = await Promise.all([
      api.listDatasets(),
      api.listModels(),
      api.health().catch(() => null),
    ]);
    setDatasets(ds);
    setModels(ms);
    setHealth(h);
    if (ds.length > 0 && !datasetId) setDatasetId(ds[0].id);
    if (ms.length > 0 && !selectedRun) setSelectedRun(ms[0]);
  };

  useEffect(() => {
    let active = true;
    (async () => {
      const [ds, ms, h] = await Promise.all([
        api.listDatasets(),
        api.listModels(),
        api.health().catch(() => null),
      ]);
      if (!active) return;
      setDatasets(ds);
      setModels(ms);
      setHealth(h);
      if (ds.length > 0) setDatasetId((prev) => prev || ds[0].id);
      if (ms.length > 0) setSelectedRun((prev) => prev || ms[0]);
    })();
    return () => {
      active = false;
    };
  }, []);

  const watchTrainingRun = (modelId: string) => {
    let closed = false;
    const ws = new WebSocket(`${WS_BASE}/api/training/${modelId}/stream`);
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "ping") return;
      setSelectedRun((prev) =>
        prev && prev.id === modelId
          ? {
              ...prev,
              status: msg.status ?? prev.status,
              current_epoch: msg.current_epoch ?? prev.current_epoch,
              metrics: msg.metrics ?? prev.metrics,
              logs: msg.logs ?? prev.logs,
            }
          : prev
      );
      if (msg.type === "completed" || msg.type === "failed") {
        closed = true;
        ws.close();
        void refresh();
      }
    };

    const poll = setInterval(async () => {
      if (closed) {
        clearInterval(poll);
        return;
      }
      try {
        const st = await api.getTrainingStatus(modelId);
        setSelectedRun(st);
        if (st.status === "completed" || st.status === "failed" || st.status === "stopped") {
          closed = true;
          clearInterval(poll);
          ws.close();
          await refresh();
        }
      } catch {
        clearInterval(poll);
      }
    }, 1000);
  };

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!datasetId) return;
    setSubmitting(true);
    try {
      const tm = await api.startTraining({
        name,
        architecture,
        dataset_id: datasetId,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        num_points: numPoints,
        voxel_size: 0.35,
        augmentation,
      });
      setSelectedRun(tm);
      setModels((prev) => [tm, ...prev]);
      watchTrainingRun(tm.id);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto bg-black p-5">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#222225] pb-3">
          <div>
            <h1 className="flex items-center gap-2 font-mono text-base font-bold tracking-wide text-zinc-100">
              <BrainCircuit className="h-4 w-4 text-amber-500" /> PYTORCH TRAINING LAB
            </h1>
            <p className="mt-0.5 text-xs text-zinc-500">
              Train PointNet++ and VoxelUNet3D segmentation CNNs with auto-ONNX export.
            </p>
          </div>
          {health && (
            <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] px-3 py-1 font-mono text-[11px] text-emerald-400">
              {health.gpu_name ? `GPU: ${health.gpu_name}` : "CPU Mode"} • PyTorch{" "}
              {health.pytorch_version}
            </div>
          )}
        </div>

        <div className="grid gap-4 lg:grid-cols-3">
          {/* Launch Form */}
          <form
            onSubmit={handleStart}
            className="space-y-3 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4"
          >
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">
              Training Hyperparameters
            </div>

            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">
                Model Name
              </label>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600"
              />
            </div>

            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">
                CNN Architecture
              </label>
              <select
                value={architecture}
                onChange={(e) => setArchitecture(e.target.value as "voxel_unet" | "pointnet2")}
                className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600"
              >
                <option value="voxel_unet">VoxelUNet3D (3D Conv + Point Fusion)</option>
                <option value="pointnet2">PointNet++ (Set Abstraction)</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">
                Training Dataset
              </label>
              <select
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2.5 font-mono">
              <div>
                <label className="mb-1 block text-[10px] uppercase text-zinc-400">Epochs</label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[10px] uppercase text-zinc-400">Batch Size</label>
                <input
                  type="number"
                  min={1}
                  max={32}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[10px] uppercase text-zinc-400">LR</label>
                <input
                  type="number"
                  step={0.0005}
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-[10px] uppercase text-zinc-400">Pts/Block</label>
                <select
                  value={numPoints}
                  onChange={(e) => setNumPoints(Number(e.target.value))}
                  className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1.5 text-xs text-zinc-100"
                >
                  <option value={1024}>1,024</option>
                  <option value={2048}>2,048</option>
                  <option value={4096}>4,096</option>
                </select>
              </div>
            </div>

            <label className="flex cursor-pointer items-center justify-between rounded-sm border border-[#222225] bg-[#111113] px-3 py-2 text-xs text-zinc-300">
              <span>3D Rotation &amp; Scale Augmentation</span>
              <input
                type="checkbox"
                checked={augmentation}
                onChange={(e) => setAugmentation(e.target.checked)}
                className="accent-amber-600"
              />
            </label>

            <button
              type="submit"
              disabled={submitting || !datasetId}
              className="flex w-full items-center justify-center gap-2 rounded-sm bg-amber-600 py-2 font-mono text-xs font-semibold text-black hover:bg-amber-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {submitting ? "Starting..." : "Start PyTorch Training"}
            </button>
          </form>

          {/* Live Monitor */}
          <div className="space-y-3 lg:col-span-2">
            {selectedRun ? (
              <>
                <div className="flex items-center justify-between rounded-sm border border-[#222225] bg-[#0a0a0a] p-3.5">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-zinc-100">{selectedRun.name}</span>
                      <span className="rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-0.5 font-mono text-[10px] uppercase text-amber-400">
                        {selectedRun.architecture}
                      </span>
                      <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 font-mono text-[10px] uppercase text-zinc-300">
                        {selectedRun.status}
                      </span>
                    </div>
                    <div className="mt-1 font-mono text-[11px] tabular-nums text-zinc-400">
                      Epoch {selectedRun.current_epoch}/{selectedRun.total_epochs} • Best mIoU:{" "}
                      <span className="text-emerald-400">
                        {((selectedRun.metrics?.miou || 0) * 100).toFixed(1)}%
                      </span>{" "}
                      • Overall Acc:{" "}
                      <span className="text-amber-400">
                        {((selectedRun.metrics?.overall_acc || 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                  {selectedRun.status === "training" && (
                    <button
                      onClick={() => void api.stopTraining(selectedRun.id)}
                      className="flex items-center gap-1 rounded-sm border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 font-mono text-xs font-medium text-rose-300 hover:bg-rose-500/25"
                    >
                      <Square className="h-3 w-3 fill-current" /> Stop Early
                    </button>
                  )}
                </div>

                <MetricsChart
                  history={selectedRun.metrics?.epoch_history || []}
                  perClassIou={selectedRun.metrics?.per_class_iou}
                />

                <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-3">
                  <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                    Trainer Log
                  </div>
                  <div className="max-h-36 space-y-0.5 overflow-y-auto rounded-sm bg-black p-2 font-mono text-[11px] text-zinc-300">
                    {(selectedRun.logs || []).map((l, idx) => (
                      <div key={idx}>{l}</div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="flex h-64 items-center justify-center rounded-sm border border-dashed border-[#222225] font-mono text-xs text-zinc-600">
                Configure hyperparameters on the left and start a PyTorch training run.
              </div>
            )}
          </div>
        </div>

        {/* Training History */}
        <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
          <div className="mb-3 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            Training Run History
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead className="border-b border-[#222225] text-[10px] uppercase text-zinc-500">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Architecture</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Epochs</th>
                  <th className="py-2 pr-4">mIoU</th>
                  <th className="py-2">Accuracy</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1a1a1d]">
                {models.map((m) => (
                  <tr
                    key={m.id}
                    onClick={() => setSelectedRun(m)}
                    className="cursor-pointer hover:bg-[#111113]"
                  >
                    <td className="py-2 pr-4 font-sans font-medium text-zinc-100">{m.name}</td>
                    <td className="py-2 pr-4 text-amber-400">{m.architecture}</td>
                    <td className="py-2 pr-4 uppercase text-zinc-300">{m.status}</td>
                    <td className="py-2 pr-4 text-zinc-300">
                      {m.current_epoch}/{m.total_epochs}
                    </td>
                    <td className="py-2 pr-4 text-emerald-400">
                      {((m.metrics?.miou || 0) * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 text-zinc-200">
                      {((m.metrics?.overall_acc || 0) * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
