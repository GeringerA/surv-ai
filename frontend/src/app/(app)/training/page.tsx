"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { Activity, BrainCircuit, ExternalLink, Play, Square } from "lucide-react";

import { MetricsChart } from "@/components/training/MetricsChart";
import { SliderRow } from "@/components/ui/Mini";
import { api, AugmentationConfigDTO, DatasetDTO, HealthInfo, TrainedModelDTO, WandbStatusDTO, WS_BASE } from "@/lib/api";

const AUG_PRESETS: Record<"off" | "light" | "standard" | "heavy", AugmentationConfigDTO> = {
  off: { enabled: false, rotate_z: false, rot_deg: 0, scale_range: 0, flip_xy: false, jitter_sigma: 0, point_dropout: 0, color_jitter: 0, intensity_jitter: 0, z_shift_sigma: 0 },
  light: { enabled: true, rotate_z: true, rot_deg: 45, scale_range: 0.06, flip_xy: true, jitter_sigma: 0.01, point_dropout: 0.05, color_jitter: 0.06, intensity_jitter: 0.05, z_shift_sigma: 0.02 },
  standard: { enabled: true, rotate_z: true, rot_deg: 180, scale_range: 0.12, flip_xy: true, jitter_sigma: 0.018, point_dropout: 0.1, color_jitter: 0.12, intensity_jitter: 0.1, z_shift_sigma: 0.05 },
  heavy: { enabled: true, rotate_z: true, rot_deg: 180, scale_range: 0.2, flip_xy: true, jitter_sigma: 0.035, point_dropout: 0.22, color_jitter: 0.25, intensity_jitter: 0.22, z_shift_sigma: 0.12 },
};

const inCls = "w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600";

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
  const [augPreset, setAugPreset] = useState<"off" | "light" | "standard" | "heavy">("standard");
  const [augConfig, setAugConfig] = useState<AugmentationConfigDTO>(AUG_PRESETS.standard);
  const [baseModelId, setBaseModelId] = useState("");
  const [freezeBackbone, setFreezeBackbone] = useState(false);
  const [freezeEpochs, setFreezeEpochs] = useState(2);
  const [backboneLrMult, setBackboneLrMult] = useState(0.2);
  const [annotatorSource, setAnnotatorSource] = useState("");
  const [wandbStatus, setWandbStatus] = useState<WandbStatusDTO | null>(null);
  const [wandbEnabled, setWandbEnabled] = useState(false);
  const [wandbProject, setWandbProject] = useState("survai-lidar");
  const [wandbRunName, setWandbRunName] = useState("");
  const [wandbTags, setWandbTags] = useState("");
  const [wandbMode, setWandbMode] = useState<"online" | "offline">("online");
  const [wandbLogCheckpoint, setWandbLogCheckpoint] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const transferableModels = models.filter(
    (m) => m.status === "completed" && Boolean(m.checkpoint_path) && (m.architecture === "voxel_unet" || m.architecture === "pointnet2" || m.architecture === "sparse_unet")
  );

  const fetchAll = useCallback(
    () => Promise.all([api.listDatasets(), api.listModels(), api.health().catch(() => null), api.getWandbSettings().catch(() => null)]),
    []
  );

  const applyAll = useCallback(([ds, ms, h, wb]: Awaited<ReturnType<typeof fetchAll>>, initWb = false) => {
    setDatasets(ds);
    setModels(ms);
    setHealth(h);
    if (wb) {
      setWandbStatus(wb);
      setWandbProject(wb.project || "survai-lidar");
      setWandbMode(wb.mode === "offline" ? "offline" : "online");
      if (initWb && wb.has_api_key && wb.mode !== "disabled") setWandbEnabled(true);
    }
    if (ds.length > 0) setDatasetId((p) => p || ds[0].id);
    if (ms.length > 0) setSelectedRun((p) => p || ms[0]);
  }, []);

  const loadAll = async (initWb = false) => {
    applyAll(await fetchAll(), initWb);
  };

  useEffect(() => {
    let active = true;
    fetchAll().then((res) => { if (active) applyAll(res, true); }).catch(() => {});
    return () => { active = false; };
  }, [fetchAll, applyAll]);

  const watchTrainingRun = (modelId: string) => {
    let closed = false;
    const stop = () => { closed = true; clearInterval(poll); ws.close(); void loadAll(); };
    const ws = new WebSocket(`${WS_BASE}/api/training/${modelId}/stream`);
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "ping") return;
      setSelectedRun((prev) =>
        prev && prev.id === modelId
          ? { ...prev, status: msg.status ?? prev.status, current_epoch: msg.current_epoch ?? prev.current_epoch, metrics: msg.metrics ?? prev.metrics, logs: msg.logs ?? prev.logs }
          : prev
      );
      if (msg.type === "completed" || msg.type === "failed") stop();
    };
    const poll = setInterval(async () => {
      if (closed) return clearInterval(poll);
      try {
        const st = await api.getTrainingStatus(modelId);
        setSelectedRun(st);
        if (st.status === "completed" || st.status === "failed" || st.status === "stopped") stop();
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
        name, architecture, dataset_id: datasetId, epochs, batch_size: batchSize, learning_rate: learningRate,
        num_points: numPoints, voxel_size: 0.35, augmentation: augConfig.enabled, annotator_id: annotatorSource || null,
        base_model_id: baseModelId || null, freeze_backbone: baseModelId ? freezeBackbone : false,
        freeze_epochs: baseModelId ? freezeEpochs : 0, backbone_lr_mult: baseModelId ? backboneLrMult : 0.2,
        aug_config: augConfig, wandb_enabled: wandbEnabled,
        wandb_project: wandbEnabled ? wandbProject.trim() || undefined : undefined,
        wandb_run_name: wandbEnabled ? wandbRunName.trim() || undefined : undefined,
        wandb_tags: wandbEnabled ? wandbTags.split(",").map((t) => t.trim()).filter(Boolean) : [],
        wandb_mode: wandbEnabled ? wandbMode : undefined, wandb_log_checkpoint: wandbEnabled ? wandbLogCheckpoint : false,
      });
      setSelectedRun(tm);
      setModels((p) => [tm, ...p]);
      watchTrainingRun(tm.id);
    } finally {
      setSubmitting(false);
    }
  };

  const augSliders = [
    { label: "Z Rot (±°)", val: `${augConfig.rot_deg}°`, v: augConfig.rot_deg, min: 0, max: 180, step: 15, set: (n: number) => setAugConfig({ ...augConfig, rot_deg: n, rotate_z: n > 0 }) },
    { label: "Scale (±%)", val: `${Math.round(augConfig.scale_range * 100)}%`, v: augConfig.scale_range, min: 0, max: 0.35, step: 0.02, set: (n: number) => setAugConfig({ ...augConfig, scale_range: n }) },
    { label: "Dropout", val: `${Math.round(augConfig.point_dropout * 100)}%`, v: augConfig.point_dropout, min: 0, max: 0.4, step: 0.05, set: (n: number) => setAugConfig({ ...augConfig, point_dropout: n }) },
    { label: "XYZ Jitter", val: `${augConfig.jitter_sigma.toFixed(3)}m`, v: augConfig.jitter_sigma, min: 0, max: 0.06, step: 0.005, set: (n: number) => setAugConfig({ ...augConfig, jitter_sigma: n }) },
    { label: "Color Jitter", val: `${Math.round(augConfig.color_jitter * 100)}%`, v: augConfig.color_jitter, min: 0, max: 0.35, step: 0.05, set: (n: number) => setAugConfig({ ...augConfig, color_jitter: n }) },
    { label: "Int Jitter", val: `${Math.round(augConfig.intensity_jitter * 100)}%`, v: augConfig.intensity_jitter, min: 0, max: 0.35, step: 0.05, set: (n: number) => setAugConfig({ ...augConfig, intensity_jitter: n }) },
  ];

  return (
    <div className="h-full overflow-y-auto bg-black p-5">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#222225] pb-3">
          <div>
            <h1 className="flex items-center gap-2 font-mono text-base font-bold tracking-wide text-zinc-100">
              <BrainCircuit className="h-4 w-4 text-amber-500" /> PYTORCH TRAINING LAB
            </h1>
            <p className="mt-0.5 text-xs text-zinc-500">Train PointNet++ and VoxelUNet3D segmentation CNNs with auto-ONNX export.</p>
          </div>
          {health && (
            <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] px-3 py-1 font-mono text-[11px] text-emerald-400">
              {health.gpu_name ? `GPU: ${health.gpu_name}` : "CPU Mode"} • PyTorch {health.pytorch_version}
            </div>
          )}
        </div>

        <div className="grid gap-4 lg:grid-cols-3">
          <form onSubmit={handleStart} className="space-y-3 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">Training Hyperparameters</div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">Model Name</label>
              <input value={name} onChange={(e) => setName(e.target.value)} required className={inCls} />
            </div>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">Transfer Learning Base Checkpoint</label>
              <select
                value={baseModelId}
                onChange={(e) => {
                  const id = e.target.value;
                  setBaseModelId(id);
                  const m = transferableModels.find((x) => x.id === id);
                  if (m && (m.architecture === "voxel_unet" || m.architecture === "pointnet2")) {
                    setArchitecture(m.architecture);
                    setLearningRate(0.0008);
                  }
                }}
                className={inCls}
              >
                <option value="">Train from Scratch (Random Init)</option>
                {transferableModels.map((m) => (
                  <option key={m.id} value={m.id}>Fine-tune: {m.name} ({m.architecture} • mIoU {((m.metrics?.miou || 0) * 100).toFixed(1)}%)</option>
                ))}
              </select>
            </div>

            {baseModelId && (
              <div className="space-y-2 rounded-sm border border-amber-600/30 bg-amber-950/15 p-2.5 font-mono text-[10px]">
                <div className="font-semibold uppercase tracking-wider text-amber-400">Transfer Fine-Tuning Strategy</div>
                <label className="flex cursor-pointer items-center justify-between text-zinc-300">
                  <span>Freeze Backbone Permanently</span>
                  <input type="checkbox" checked={freezeBackbone} onChange={(e) => setFreezeBackbone(e.target.checked)} className="accent-amber-600" />
                </label>
                <div className="grid grid-cols-2 gap-2">
                  <label className="space-y-0.5">
                    <span className="text-zinc-400">Warmup Freeze Epochs</span>
                    <input type="number" min={0} max={50} disabled={freezeBackbone} value={freezeEpochs} onChange={(e) => setFreezeEpochs(Number(e.target.value))} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2 py-1 text-zinc-100 disabled:opacity-40" />
                  </label>
                  <SliderRow label="Backbone LR" valueLabel={`${backboneLrMult}×`} value={backboneLrMult} min={0.05} max={1.0} step={0.05} onChange={setBackboneLrMult} />
                </div>
              </div>
            )}

            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">CNN Architecture</label>
              <select value={architecture} disabled={Boolean(baseModelId)} onChange={(e) => setArchitecture(e.target.value as "voxel_unet" | "pointnet2")} className={`${inCls} disabled:opacity-60`}>
                <option value="voxel_unet">VoxelUNet3D (3D Conv + Point Fusion)</option>
                <option value="pointnet2">PointNet++ (Set Abstraction)</option>
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">Training Dataset</label>
                <select value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className={inCls}>
                  {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              </div>
              <div>
                <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">Label Layer Override</label>
                <select value={annotatorSource} onChange={(e) => setAnnotatorSource(e.target.value)} className={inCls}>
                  <option value="">Dataset Default</option>
                  <option value="lead-surveyor">Surveyor Edits</option>
                  <option value="ai">AI Layer</option>
                  <option value="consensus">Consensus</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 font-mono">
              {[
                { lbl: "Epochs", val: epochs, min: 1, max: 100, step: 1, set: setEpochs },
                { lbl: "Batch Size", val: batchSize, min: 1, max: 32, step: 1, set: setBatchSize },
                { lbl: "LR", val: learningRate, step: 0.0005, set: setLearningRate },
              ].map((f) => (
                <div key={f.lbl}>
                  <label className="mb-1 block text-[10px] uppercase text-zinc-400">{f.lbl}</label>
                  <input type="number" min={f.min} max={f.max} step={f.step} value={f.val} onChange={(e) => f.set(Number(e.target.value))} className={inCls} />
                </div>
              ))}
              <div>
                <label className="mb-1 block text-[10px] uppercase text-zinc-400">Pts/Block</label>
                <select value={numPoints} onChange={(e) => setNumPoints(Number(e.target.value))} className={inCls}>
                  {[1024, 2048, 4096].map((n) => <option key={n} value={n}>{n.toLocaleString()}</option>)}
                </select>
              </div>
            </div>

            <div className="space-y-2 rounded-sm border border-[#222225] bg-[#111113] p-2.5 font-mono text-[10px]">
              <div className="flex items-center justify-between">
                <span className="font-semibold uppercase tracking-wider text-zinc-300">Data Augmentation</span>
                <div className="flex gap-1">
                  {(["off", "light", "standard", "heavy"] as const).map((p) => (
                    <button key={p} type="button" onClick={() => { setAugPreset(p); setAugConfig(AUG_PRESETS[p]); }} className={`rounded-sm px-1.5 py-0.5 uppercase ${augPreset === p ? "bg-amber-600 font-semibold text-black" : "bg-black text-zinc-400 hover:text-zinc-200"}`}>
                      {p}
                    </button>
                  ))}
                </div>
              </div>
              {augConfig.enabled && (
                <div className="grid grid-cols-2 gap-x-2.5 gap-y-1.5 pt-1 text-zinc-400">
                  {augSliders.map((s) => (
                    <SliderRow key={s.label} label={s.label} valueLabel={s.val} value={s.v} min={s.min} max={s.max} step={s.step} onChange={s.set} />
                  ))}
                  <label className="col-span-2 flex cursor-pointer items-center justify-between pt-0.5 text-zinc-300">
                    <span>Mirror XY Flip &amp; Z Shift ({augConfig.z_shift_sigma}m)</span>
                    <input type="checkbox" checked={augConfig.flip_xy} onChange={(e) => setAugConfig({ ...augConfig, flip_xy: e.target.checked })} className="accent-amber-600" />
                  </label>
                </div>
              )}
            </div>

            <div className="space-y-2 rounded-sm border border-[#222225] bg-[#111113] p-2.5 font-mono text-[10px]">
              <div className="flex items-center justify-between">
                <label className="flex cursor-pointer items-center gap-1.5 font-semibold uppercase tracking-wider text-zinc-200">
                  <input type="checkbox" checked={wandbEnabled} onChange={(e) => setWandbEnabled(e.target.checked)} className="accent-amber-600" />
                  <Activity className="h-3.5 w-3.5 text-amber-500" /> <span>W&amp;B Experiment</span>
                </label>
                <Link href="/info" className={`rounded-sm px-1.5 py-0.5 text-[9px] ${wandbStatus?.has_api_key ? "bg-emerald-500/15 text-emerald-300" : "bg-zinc-800 text-amber-300 hover:text-amber-200"}`}>
                  {wandbStatus?.has_api_key ? "Key Ready" : "Offline / Setup →"}
                </Link>
              </div>
              {wandbEnabled && (
                <div className="grid grid-cols-2 gap-2 pt-1 text-zinc-400">
                  <label className="space-y-0.5"><span>Project</span><input value={wandbProject} onChange={(e) => setWandbProject(e.target.value)} placeholder="survai-lidar" className="w-full rounded-sm border border-[#323238] bg-black px-2 py-1 text-[11px] text-zinc-100" /></label>
                  <label className="space-y-0.5">
                    <span>Mode</span>
                    <select value={wandbMode} onChange={(e) => setWandbMode(e.target.value as "online" | "offline")} className="w-full rounded-sm border border-[#323238] bg-black px-2 py-1 text-[11px] text-zinc-100">
                      <option value="online">Online (Cloud)</option>
                      <option value="offline">Offline (Local)</option>
                    </select>
                  </label>
                  <label className="space-y-0.5"><span>Run Name</span><input value={wandbRunName} onChange={(e) => setWandbRunName(e.target.value)} placeholder="optional override" className="w-full rounded-sm border border-[#323238] bg-black px-2 py-1 text-[11px] text-zinc-100" /></label>
                  <label className="space-y-0.5"><span>Tags</span><input value={wandbTags} onChange={(e) => setWandbTags(e.target.value)} placeholder="curb, transfer" className="w-full rounded-sm border border-[#323238] bg-black px-2 py-1 text-[11px] text-zinc-100" /></label>
                  <label className="col-span-2 flex cursor-pointer items-center justify-between text-zinc-300">
                    <span>Log .pt Checkpoint Artifact</span>
                    <input type="checkbox" checked={wandbLogCheckpoint} onChange={(e) => setWandbLogCheckpoint(e.target.checked)} className="accent-amber-600" />
                  </label>
                </div>
              )}
            </div>

            <button type="submit" disabled={submitting || !datasetId} className="flex w-full items-center justify-center gap-2 rounded-sm bg-amber-600 py-2 font-mono text-xs font-semibold text-black hover:bg-amber-500 disabled:opacity-50">
              <Play className="h-3.5 w-3.5 fill-current" /> {submitting ? "Starting..." : "Start PyTorch Training"}
            </button>
          </form>

          <div className="space-y-3 lg:col-span-2">
            {selectedRun ? (
              <>
                <div className="flex items-center justify-between rounded-sm border border-[#222225] bg-[#0a0a0a] p-3.5">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-zinc-100">{selectedRun.name}</span>
                      <span className="rounded-sm border border-[#2e2e33] bg-[#111113] px-2 py-0.5 font-mono text-[10px] uppercase text-amber-400">{selectedRun.architecture}</span>
                      <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 font-mono text-[10px] uppercase text-zinc-300">{selectedRun.status}</span>
                      {selectedRun.metrics?.wandb_url ? (
                        <a href={selectedRun.metrics.wandb_url} target="_blank" rel="noreferrer" className="flex items-center gap-1 rounded-sm border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-amber-300 hover:bg-amber-500/25">
                          W&amp;B <ExternalLink className="h-2.5 w-2.5" />
                        </a>
                      ) : selectedRun.metrics?.wandb_enabled ? (
                        <span className="rounded-sm border border-zinc-700 bg-[#111113] px-2 py-0.5 font-mono text-[10px] text-zinc-400">W&amp;B ({selectedRun.metrics.wandb_mode || "offline"})</span>
                      ) : null}
                    </div>
                    <div className="mt-1 font-mono text-[11px] tabular-nums text-zinc-400">
                      Epoch {selectedRun.current_epoch}/{selectedRun.total_epochs} • Best mIoU: <span className="text-emerald-400">{((selectedRun.metrics?.miou || 0) * 100).toFixed(1)}%</span> • Overall Acc: <span className="text-amber-400">{((selectedRun.metrics?.overall_acc || 0) * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                  {selectedRun.status === "training" && (
                    <button onClick={() => void api.stopTraining(selectedRun.id)} className="flex items-center gap-1 rounded-sm border border-rose-500/40 bg-rose-500/15 px-3 py-1.5 font-mono text-xs font-medium text-rose-300 hover:bg-rose-500/25">
                      <Square className="h-3 w-3 fill-current" /> Stop Early
                    </button>
                  )}
                </div>
                <MetricsChart history={selectedRun.metrics?.epoch_history || []} perClassIou={selectedRun.metrics?.per_class_iou} />
                <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-3">
                  <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-zinc-500">Trainer Log</div>
                  <div className="max-h-36 space-y-0.5 overflow-y-auto rounded-sm bg-black p-2 font-mono text-[11px] text-zinc-300">
                    {(selectedRun.logs || []).map((l, idx) => <div key={idx}>{l}</div>)}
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

        <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
          <div className="mb-3 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Training Run History</div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs tabular-nums">
              <thead className="border-b border-[#222225] text-[10px] uppercase text-zinc-500">
                <tr>{["Model", "Architecture", "Status", "Epochs", "mIoU", "Accuracy", "Experiment"].map((h) => <th key={h} className="py-2 pr-4">{h}</th>)}</tr>
              </thead>
              <tbody className="divide-y divide-[#1a1a1d]">
                {models.map((m) => (
                  <tr key={m.id} onClick={() => setSelectedRun(m)} className="cursor-pointer hover:bg-[#111113]">
                    <td className="py-2 pr-4 font-sans font-medium text-zinc-100">{m.name}</td>
                    <td className="py-2 pr-4 text-amber-400">{m.architecture}</td>
                    <td className="py-2 pr-4 uppercase text-zinc-300">{m.status}</td>
                    <td className="py-2 pr-4 text-zinc-300">{m.current_epoch}/{m.total_epochs}</td>
                    <td className="py-2 pr-4 text-emerald-400">{((m.metrics?.miou || 0) * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-4 text-zinc-200">{((m.metrics?.overall_acc || 0) * 100).toFixed(1)}%</td>
                    <td className="py-2" onClick={(e) => e.stopPropagation()}>
                      {m.metrics?.wandb_url ? (
                        <a href={m.metrics.wandb_url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-amber-400 hover:underline">W&amp;B <ExternalLink className="h-3 w-3" /></a>
                      ) : m.metrics?.wandb_enabled ? <span className="text-zinc-500">offline</span> : <span className="text-zinc-700">—</span>}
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
