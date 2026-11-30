"use client";

import React, { useEffect, useState } from "react";
import { Database, DownloadCloud, Plus, Trash2 } from "lucide-react";
import {
  Bar,
  BarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { api, DatasetDTO, PointCloudDTO, PublicDatasetCatalogItem } from "@/lib/api";
import { CLASS_BY_ID } from "@/lib/classes";
import { formatNumber } from "@/lib/utils";

export default function DatasetsPage() {
  const [datasets, setDatasets] = useState<DatasetDTO[]>([]);
  const [pointClouds, setPointClouds] = useState<PointCloudDTO[]>([]);
  const [catalog, setCatalog] = useState<PublicDatasetCatalogItem[]>([]);

  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const [selectedPcIds, setSelectedPcIds] = useState<string[]>([]);
  const [trainRatio, setTrainRatio] = useState(0.7);
  const [valRatio, setValRatio] = useState(0.15);
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    const [ds, pcs, cat] = await Promise.all([
      api.listDatasets(),
      api.listPointClouds(),
      api.listPublicCatalog(),
    ]);
    setDatasets(ds);
    setPointClouds(pcs);
    setCatalog(cat);
    if (pcs.length > 0 && selectedPcIds.length === 0) {
      setSelectedPcIds([pcs[0].id]);
    }
  };

  useEffect(() => {
    let active = true;
    (async () => {
      const [ds, pcs, cat] = await Promise.all([
        api.listDatasets(),
        api.listPointClouds(),
        api.listPublicCatalog(),
      ]);
      if (!active) return;
      setDatasets(ds);
      setPointClouds(pcs);
      setCatalog(cat);
      if (pcs.length > 0) setSelectedPcIds((prev) => (prev.length === 0 ? [pcs[0].id] : prev));
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || selectedPcIds.length === 0) return;
    setBusy(true);
    try {
      await api.createDataset({
        name: name.trim(),
        description: desc.trim(),
        point_cloud_ids: selectedPcIds,
        train_ratio: trainRatio,
        val_ratio: valRatio,
        test_ratio: Math.max(0.05, +(1 - trainRatio - valRatio).toFixed(2)),
      });
      setName("");
      setDesc("");
      await refresh();
    } finally {
      setBusy(false);
    }
  };

  const handleImportPublic = async (catalogId: string) => {
    setBusy(true);
    try {
      await api.importPublicDataset({ catalog_id: catalogId, num_points: 80000 });
      await refresh();
    } finally {
      setBusy(false);
    }
  };

  const togglePc = (id: string) => {
    setSelectedPcIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  return (
    <div className="h-full overflow-y-auto bg-black p-5">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="flex items-center justify-between border-b border-[#222225] pb-3">
          <div>
            <h1 className="flex items-center gap-2 font-mono text-base font-bold tracking-wide text-zinc-100">
              <Database className="h-4 w-4 text-amber-500" /> DATASET MANAGER
            </h1>
            <p className="mt-0.5 text-xs text-zinc-500">
              Compile labeled LiDAR tiles into train/val/test splits or adapt public benchmarks.
            </p>
          </div>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <form
            onSubmit={handleCreate}
            className="space-y-3 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4"
          >
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">
              Create Custom Dataset
            </div>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Dataset name (e.g. Urban Curb Split v2)"
              required
              className="w-full rounded-sm border border-[#323238] bg-[#111113] px-3 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600"
            />
            <input
              value={desc}
              onChange={(e) => setDesc(e.target.value)}
              placeholder="Description..."
              className="w-full rounded-sm border border-[#323238] bg-[#111113] px-3 py-1.5 text-xs text-zinc-100 outline-none focus:border-amber-600"
            />

            <div>
              <div className="mb-1.5 font-mono text-[10px] uppercase text-zinc-400">
                Select Labeled Point Clouds
              </div>
              <div className="max-h-32 space-y-1 overflow-y-auto rounded-sm border border-[#222225] bg-black p-2">
                {pointClouds.map((pc) => (
                  <label
                    key={pc.id}
                    className="flex cursor-pointer items-center justify-between rounded-sm px-2 py-1 text-xs hover:bg-[#141416]"
                  >
                    <span className="flex items-center gap-2 text-zinc-200">
                      <input
                        type="checkbox"
                        checked={selectedPcIds.includes(pc.id)}
                        onChange={() => togglePc(pc.id)}
                        className="accent-amber-600"
                      />
                      <span>{pc.name}</span>
                    </span>
                    <span className="font-mono text-[10px] tabular-nums text-zinc-500">
                      {formatNumber(pc.point_count)} pts
                    </span>
                  </label>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 font-mono text-[11px]">
              <div>
                <label className="text-zinc-400">Train ({Math.round(trainRatio * 100)}%)</label>
                <input
                  type="range"
                  min={0.5}
                  max={0.85}
                  step={0.05}
                  value={trainRatio}
                  onChange={(e) => setTrainRatio(parseFloat(e.target.value))}
                  className="w-full accent-amber-600"
                />
              </div>
              <div>
                <label className="text-zinc-400">Val ({Math.round(valRatio * 100)}%)</label>
                <input
                  type="range"
                  min={0.05}
                  max={0.3}
                  step={0.05}
                  value={valRatio}
                  onChange={(e) => setValRatio(parseFloat(e.target.value))}
                  className="w-full accent-amber-600"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={busy}
              className="flex w-full items-center justify-center gap-1.5 rounded-sm bg-amber-600 py-2 font-mono text-xs font-semibold text-black hover:bg-amber-500 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" /> Build Dataset
            </button>
          </form>

          {/* Public Benchmarks */}
          <div className="space-y-2.5 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">
              Public LiDAR Benchmarks
            </div>
            {catalog.map((c) => (
              <div
                key={c.id}
                className="flex items-start justify-between gap-3 rounded-sm border border-[#222225] bg-[#111113] p-3"
              >
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-zinc-100">{c.name}</span>
                    <span className="rounded-sm border border-[#2e2e33] bg-black px-1.5 py-0.5 font-mono text-[10px] text-amber-400">
                      {c.point_count_label}
                    </span>
                  </div>
                  <p className="text-[11px] text-zinc-400">{c.description}</p>
                </div>
                <button
                  onClick={() => void handleImportPublic(c.id)}
                  disabled={busy}
                  className="flex shrink-0 items-center gap-1 rounded-sm border border-[#323238] bg-[#18181b] px-2.5 py-1.5 font-mono text-[10px] font-medium text-zinc-200 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-50"
                >
                  <DownloadCloud className="h-3.5 w-3.5" /> Import Split
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Registered Datasets List */}
        <div className="space-y-3">
          <h2 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
            Registered Datasets ({datasets.length})
          </h2>
          <div className="grid gap-4 md:grid-cols-2">
            {datasets.map((ds) => {
              const distData = Object.entries(ds.class_distribution || {}).map(([cid, cnt]) => ({
                name: CLASS_BY_ID[Number(cid)]?.name || `C${cid}`,
                count: cnt,
              }));
              return (
                <div
                  key={ds.id}
                  className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4"
                >
                  <div className="flex items-start justify-between">
                    <div>
                      <div className="text-sm font-semibold text-zinc-100">{ds.name}</div>
                      <div className="mt-0.5 text-xs text-zinc-500">{ds.description}</div>
                      <div className="mt-2 flex gap-1.5 font-mono text-[10px]">
                        <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 tabular-nums text-amber-400">
                          {formatNumber(ds.total_points)} pts
                        </span>
                        <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 text-zinc-300">
                          {Math.round(ds.train_ratio * 100)}/{Math.round(ds.val_ratio * 100)}/
                          {Math.round(ds.test_ratio * 100)} split
                        </span>
                        <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 uppercase text-zinc-400">
                          {ds.source_type}
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={async () => {
                        await api.deleteDataset(ds.id);
                        await refresh();
                      }}
                      className="rounded-sm p-1.5 text-zinc-500 hover:bg-[#18181b] hover:text-rose-400"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  {distData.length > 0 && (
                    <div className="mt-3 h-36 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={distData}>
                          <XAxis dataKey="name" stroke="#71717a" fontSize={10} />
                          <YAxis stroke="#71717a" fontSize={10} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "#0a0a0a",
                              borderColor: "#323238",
                              fontSize: "11px",
                            }}
                          />
                          <Bar dataKey="count" fill="#d97706" radius={[1, 1, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
