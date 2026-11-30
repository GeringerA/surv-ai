"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, Cpu, Download, ExternalLink, Gauge, Layers, Loader2, Sparkles, Trash2 } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api, API_BASE, HFCatalogItem, TrainedModelDTO } from "@/lib/api";
import { CLASS_DEFINITIONS } from "@/lib/classes";
import { formatNumber } from "@/lib/utils";

export default function ModelsRegistryPage() {
  const [models, setModels] = useState<TrainedModelDTO[]>([]);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [hfCatalog, setHfCatalog] = useState<HFCatalogItem[]>([]);
  const [hfInput, setHfInput] = useState("");
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);

  const refresh = async () => {
    const list = await api.listModels();
    setModels(list);
  };

  useEffect(() => {
    let active = true;
    (async () => {
      const [list, cat] = await Promise.all([
        api.listModels(),
        api.getHfCatalog().catch(() => ({ installed: false, models: [] as HFCatalogItem[] })),
      ]);
      if (active) {
        setModels(list);
        setHfCatalog(cat.models);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleImportHf = async (urlOrId?: string) => {
    const target = (urlOrId ?? hfInput).trim();
    if (!target || hfLoading) return;
    setHfLoading(true);
    setHfError(null);
    try {
      await api.importHfModel({ url_or_id: target, activate: true });
      if (!urlOrId) setHfInput("");
      await refresh();
    } catch (err) {
      setHfError(err instanceof Error ? err.message : String(err));
    } finally {
      setHfLoading(false);
    }
  };

  const completed = models.filter((m) => m.status === "completed" || m.status === "stopped");
  const topTwo = completed.slice(0, 2);
  const compareData = CLASS_DEFINITIONS.filter((c) => c.id > 0).map((c) => {
    const row: Record<string, string | number> = { name: c.name };
    topTwo.forEach((m, idx) => {
      const val = m.metrics?.per_class_iou?.[c.name] ?? 0;
      row[`m${idx}`] = Math.round(val * 1000) / 10;
    });
    return row;
  });

  return (
    <div className="h-full overflow-y-auto bg-black p-5">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="border-b border-[#222225] pb-3">
          <h1 className="flex items-center gap-2 font-mono text-base font-bold tracking-wide text-zinc-100">
            <Layers className="h-4 w-4 text-amber-500" /> MODEL REGISTRY
          </h1>
          <p className="mt-0.5 text-xs text-zinc-500">
            Compare trained checkpoints, load Hugging Face point-cloud models dynamically, and deploy to Studio.
          </p>
        </div>

        {/* Rapid Hugging Face Import Bar */}
        <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-400">
              <Sparkles className="h-3.5 w-3.5" /> Import from Hugging Face Hub (No Recompile)
            </div>
            <span className="font-mono text-[10px] text-zinc-500">
              torch-pointcloud semantic segmentation • PyTorch CUDA
            </span>
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={hfInput}
              onChange={(e) => {
                setHfInput(e.target.value);
                if (hfError) setHfError(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void handleImportHf();
                }
              }}
              placeholder="Paste Hugging Face URL or repo ID (e.g. https://huggingface.co/torch-pointcloud/kpfcnn.toronto3d.open3d)"
              className="flex-1 rounded-sm border border-[#323238] bg-[#111113] px-3 py-1.5 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 outline-none focus:border-amber-600"
            />
            <button
              onClick={() => void handleImportHf()}
              disabled={hfLoading || !hfInput.trim()}
              className="flex items-center gap-1.5 rounded-sm bg-amber-600 px-4 py-1.5 font-mono text-xs font-semibold text-black hover:bg-amber-500 disabled:opacity-40"
            >
              {hfLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              {hfLoading ? "Loading..." : "Load Model"}
            </button>
          </div>
          {hfError && (
            <div className="mt-2 rounded-sm border border-rose-500/40 bg-rose-950/30 px-2.5 py-1.5 font-mono text-[11px] text-rose-300">
              {hfError}
            </div>
          )}
          {hfCatalog.length > 0 && (
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
              <span className="font-mono text-[10px] text-zinc-500">Quick presets:</span>
              {hfCatalog.map((item) => (
                <button
                  key={item.repo_id}
                  onClick={() => void handleImportHf(item.repo_id)}
                  disabled={hfLoading}
                  title={`${item.repo_id} — ${item.notes}`}
                  className="rounded-sm border border-[#2c2c32] bg-[#141416] px-2 py-1 font-mono text-[10px] text-zinc-300 hover:border-amber-600/60 hover:text-amber-300 disabled:opacity-40"
                >
                  {item.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {topTwo.length > 0 && (
          <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
            <div className="mb-3 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              Per-Class IoU Comparison (%)
            </div>
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={compareData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f1f23" />
                  <XAxis dataKey="name" stroke="#71717a" fontSize={10} />
                  <YAxis domain={[0, 100]} stroke="#71717a" fontSize={10} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0a0a0a",
                      borderColor: "#323238",
                      fontSize: "11px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "10px" }} />
                  {topTwo.map((m, idx) => (
                    <Bar
                      key={m.id}
                      dataKey={`m${idx}`}
                      name={m.name}
                      fill={idx === 0 ? "#d97706" : "#a1a1aa"}
                      radius={[1, 1, 0, 0]}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {models.length === 0 ? (
          <div className="rounded-sm border border-dashed border-[#222225] bg-[#0a0a0a] p-10 text-center font-mono text-xs text-zinc-600">
            No trained models yet. Open Training Lab to train PointNet++ or VoxelUNet3D.
          </div>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {models.map((m) => {
              const cfg = (m.config || {}) as {
                source?: string;
                hf_repo_id?: string;
                hf_url?: string;
                dataset?: string;
                class_mapping?: Record<string, number>;
              };
              const isHf = cfg.source === "huggingface";
              return (
              <div
                key={m.id}
                className="flex flex-col justify-between rounded-sm border border-[#222225] bg-[#0a0a0a] p-4"
              >
                <div>
                  <div className="flex items-start justify-between">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-zinc-100">{m.name}</span>
                        {isHf && (
                          <span className="rounded-sm border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[9px] text-cyan-300">
                            HF HUB
                          </span>
                        )}
                        {m.onnx_path && (
                          <span className="rounded-sm border border-amber-600/40 bg-amber-600/15 px-1.5 py-0.5 font-mono text-[9px] text-amber-400">
                            ONNX
                          </span>
                        )}
                        {m.is_active && (
                          <span className="flex items-center gap-1 rounded-sm border border-emerald-600/40 bg-emerald-600/15 px-1.5 py-0.5 font-mono text-[9px] text-emerald-400">
                            <CheckCircle2 className="h-2.5 w-2.5" /> ACTIVE
                          </span>
                        )}
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-zinc-400">
                        <span className="text-amber-400">{m.architecture}</span> •{" "}
                        {isHf
                          ? `dataset: ${cfg.dataset || "pointcloud"}`
                          : `${formatNumber(m.metrics?.param_count || 0)} params`}{" "}
                        • {m.status}
                      </div>
                      {isHf && cfg.hf_repo_id && (
                        <a
                          href={cfg.hf_url || `https://huggingface.co/${cfg.hf_repo_id}`}
                          target="_blank"
                          rel="noreferrer"
                          className="mt-1 inline-flex items-center gap-1 font-mono text-[10px] text-cyan-300 hover:underline"
                        >
                          {cfg.hf_repo_id} <ExternalLink className="h-2.5 w-2.5" />
                        </a>
                      )}
                    </div>
                  </div>

                  <div className="mt-3 grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                    <div className="rounded-sm border border-[#222225] bg-[#111113] p-2">
                      <div className="text-[10px] text-zinc-500">mIoU</div>
                      <div className="mt-0.5 text-sm font-bold text-emerald-400">
                        {((m.metrics?.miou || 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-sm border border-[#222225] bg-[#111113] p-2">
                      <div className="text-[10px] text-zinc-500">Accuracy</div>
                      <div className="mt-0.5 text-sm font-bold text-zinc-100">
                        {((m.metrics?.overall_acc || 0) * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-sm border border-[#222225] bg-[#111113] p-2">
                      <div className="text-[10px] text-zinc-500">{isHf ? "Classes" : "Epochs"}</div>
                      <div className="mt-0.5 text-sm font-bold text-zinc-300">
                        {isHf ? Object.keys(cfg.class_mapping || {}).length : `${m.current_epoch}/${m.total_epochs}`}
                      </div>
                    </div>
                  </div>

                  {isHf && cfg.class_mapping && (
                    <div className="mt-2.5 flex flex-wrap gap-1 rounded-sm border border-[#222225] bg-[#111113] p-2 font-mono text-[10px] text-zinc-400">
                      {Object.entries(cfg.class_mapping).map(([src, tid]) => (
                        <span key={src} className="rounded-sm bg-black px-1.5 py-0.5 text-[9px] text-zinc-300">
                          {src}→{CLASS_DEFINITIONS[tid]?.name || "Unclassified"}
                        </span>
                      ))}
                    </div>
                  )}

                  {m.metrics?.benchmark && (
                    <div className="mt-2.5 rounded-sm border border-amber-600/30 bg-[#111113] p-2 font-mono text-[11px] tabular-nums">
                      <div className="flex items-center justify-between text-zinc-200">
                        <span>ONNX ({m.metrics.benchmark.onnx_provider})</span>
                        <span className="font-bold text-amber-400">
                          {m.metrics.benchmark.speedup}x speedup
                        </span>
                      </div>
                      <div className="mt-1 flex justify-between text-zinc-500">
                        <span>PyTorch: {m.metrics.benchmark.pytorch_ms} ms/blk</span>
                        <span>ONNX: {m.metrics.benchmark.onnx_ms} ms/blk</span>
                      </div>
                    </div>
                  )}
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-[#222225] pt-3">
                  <button
                    onClick={async () => {
                      await api.activateModel(m.id);
                      await refresh();
                    }}
                    disabled={m.is_active || m.status !== "completed"}
                    className="flex-1 rounded-sm bg-amber-600 px-3 py-1.5 font-mono text-[11px] font-semibold text-black hover:bg-amber-500 disabled:bg-[#18181b] disabled:text-zinc-500"
                  >
                    {m.is_active ? "Active Model" : "Deploy"}
                  </button>
                  {!isHf && m.status === "completed" && !m.onnx_path && (
                    <button
                      onClick={async () => {
                        setBusyId(m.id);
                        try {
                          await api.exportModelOnnx(m.id);
                          await refresh();
                        } finally {
                          setBusyId(null);
                        }
                      }}
                      disabled={busyId === m.id}
                      className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2.5 py-1.5 font-mono text-[11px] text-zinc-200 hover:border-amber-600/60 disabled:opacity-40"
                    >
                      <Cpu className="h-3.5 w-3.5" /> Export ONNX
                    </button>
                  )}
                  {!isHf && m.status === "completed" && (
                    <button
                      onClick={async () => {
                        setBusyId(m.id);
                        try {
                          await api.benchmarkModel(m.id);
                          await refresh();
                        } finally {
                          setBusyId(null);
                        }
                      }}
                      disabled={busyId === m.id}
                      className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2.5 py-1.5 font-mono text-[11px] text-amber-400 hover:border-amber-600/60 disabled:opacity-40"
                    >
                      <Gauge className="h-3.5 w-3.5" /> {busyId === m.id ? "Testing..." : "Benchmark"}
                    </button>
                  )}
                  {m.onnx_path && (
                    <a
                      href={`${API_BASE}/api/models/${m.id}/download-onnx`}
                      className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2.5 py-1.5 font-mono text-[11px] text-amber-400 hover:bg-[#1f1f23]"
                    >
                      <Download className="h-3.5 w-3.5" /> .onnx
                    </a>
                  )}
                  {m.checkpoint_path && (
                    <a
                      href={`${API_BASE}/api/models/${m.id}/download`}
                      className="flex items-center gap-1 rounded-sm border border-[#323238] bg-[#141416] px-2.5 py-1.5 font-mono text-[11px] text-zinc-300 hover:bg-[#1f1f23]"
                    >
                      <Download className="h-3.5 w-3.5" /> .pt
                    </a>
                  )}
                  <button
                    onClick={async () => {
                      await api.deleteModel(m.id);
                      await refresh();
                    }}
                    className="rounded-sm border border-[#222225] p-1.5 text-zinc-500 hover:bg-[#18181b] hover:text-rose-400"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
