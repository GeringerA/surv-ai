"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Database, DownloadCloud, Plus, Trash2 } from "lucide-react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { PrivateWorkspaceGate } from "@/components/ui/PrivateWorkspaceGate";
import { api, DatasetDTO, PointCloudDTO, PointCloudLabelSummaryDTO, PublicDatasetCatalogItem } from "@/lib/api";
import { CLASS_BY_ID } from "@/lib/classes";
import { formatNumber } from "@/lib/utils";

function DatasetsContent() {
  const [datasets, setDatasets] = useState<DatasetDTO[]>([]);
  const [pointClouds, setPointClouds] = useState<PointCloudDTO[]>([]);
  const [catalog, setCatalog] = useState<PublicDatasetCatalogItem[]>([]);
  const [labelSummaryMap, setLabelSummaryMap] = useState<Record<string, PointCloudLabelSummaryDTO["layers"]>>({});

  const [name, setName] = useState("");
  const [desc, setDesc] = useState("");
  const [selectedPcIds, setSelectedPcIds] = useState<string[]>([]);
  const [labelSource, setLabelSource] = useState("auto");
  const [trainRatio, setTrainRatio] = useState(0.7);
  const [valRatio, setValRatio] = useState(0.15);
  const [busy, setBusy] = useState(false);

  const fetchAll = useCallback(
    () => Promise.all([api.listDatasets(), api.listPointClouds(), api.listPublicCatalog(), api.listPointCloudLabelSummary().catch(() => [] as PointCloudLabelSummaryDTO[])]),
    []
  );

  const applyAll = useCallback(([ds, pcs, cat, sums]: Awaited<ReturnType<typeof fetchAll>>) => {
    setDatasets(ds);
    setPointClouds(pcs);
    setCatalog(cat);
    setLabelSummaryMap(Object.fromEntries(sums.map((s) => [s.point_cloud_id, s.layers])));
    if (pcs.length > 0) setSelectedPcIds((prev) => (prev.length === 0 ? [pcs[0].id] : prev));
  }, []);

  const loadAll = async () => {
    applyAll(await fetchAll());
  };

  useEffect(() => {
    let active = true;
    fetchAll().then((res) => { if (active) applyAll(res); }).catch(() => {});
    return () => { active = false; };
  }, [fetchAll, applyAll]);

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
        label_source: labelSource,
      });
      setName("");
      setDesc("");
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const handleImportPublic = async (catalogId: string) => {
    setBusy(true);
    try {
      await api.importPublicDataset({ catalog_id: catalogId, num_points: 80000 });
      await loadAll();
    } finally {
      setBusy(false);
    }
  };

  const togglePc = (id: string) => setSelectedPcIds((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));

  return (
    <div className="h-full overflow-y-auto bg-black p-5">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="border-b border-[#222225] pb-3">
          <h1 className="flex items-center gap-2 font-mono text-base font-bold tracking-wide text-zinc-100">
            <Database className="h-4 w-4 text-amber-500" /> DATASET MANAGER
          </h1>
          <p className="mt-0.5 text-xs text-zinc-500">Compile labeled LiDAR tiles into train/val/test splits or adapt public benchmarks.</p>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <form onSubmit={handleCreate} className="space-y-3 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">Create Custom Dataset</div>
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Dataset name (e.g. Urban Curb Split v2)" required className="w-full rounded-sm border border-[#323238] bg-[#111113] px-3 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600" />
            <input value={desc} onChange={(e) => setDesc(e.target.value)} placeholder="Description..." className="w-full rounded-sm border border-[#323238] bg-[#111113] px-3 py-1.5 text-xs text-zinc-100 outline-none focus:border-amber-600" />

            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-zinc-400">Label Layer Source</label>
              <select value={labelSource} onChange={(e) => setLabelSource(e.target.value)} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 font-mono text-xs text-zinc-100 outline-none focus:border-amber-600">
                <option value="auto">Auto (Prefer Best Labeled Layer)</option>
                <option value="lead-surveyor">Surveyor / Manual Edits (lead-surveyor)</option>
                <option value="ai">AI Predictions Layer (ai)</option>
                <option value="consensus">Resolved Consensus Layer (consensus)</option>
                <option value="raw_npz">Original Source File Labels (raw NPZ)</option>
              </select>
            </div>

            <div>
              <div className="mb-1.5 font-mono text-[10px] uppercase text-zinc-400">Select Labeled Point Clouds</div>
              <div className="max-h-36 space-y-1 overflow-y-auto rounded-sm border border-[#222225] bg-black p-2">
                {pointClouds.map((pc) => {
                  const maxLabeled = (labelSummaryMap[pc.id] || []).reduce((acc, l) => Math.max(acc, l.num_labeled || 0), 0);
                  return (
                    <label key={pc.id} className="flex cursor-pointer items-center justify-between rounded-sm px-2 py-1 text-xs hover:bg-[#141416]">
                      <span className="flex items-center gap-2 text-zinc-200">
                        <input type="checkbox" checked={selectedPcIds.includes(pc.id)} onChange={() => togglePc(pc.id)} className="accent-amber-600" />
                        <span>{pc.name}</span>
                      </span>
                      <span className="font-mono text-[10px] tabular-nums text-zinc-500">
                        {maxLabeled > 0 && <span className="mr-1.5 text-emerald-400">{formatNumber(maxLabeled)} lbl •</span>}
                        {formatNumber(pc.point_count)} pts
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 font-mono text-[11px]">
              {[
                ["Train", trainRatio, 0.5, 0.85, setTrainRatio],
                ["Val", valRatio, 0.05, 0.3, setValRatio],
              ].map(([lbl, val, min, max, setter]) => (
                <div key={String(lbl)}>
                  <label className="text-zinc-400">{String(lbl)} ({Math.round((val as number) * 100)}%)</label>
                  <input type="range" min={min as number} max={max as number} step={0.05} value={val as number} onChange={(e) => (setter as (n: number) => void)(parseFloat(e.target.value))} className="w-full accent-amber-600" />
                </div>
              ))}
            </div>

            <button type="submit" disabled={busy} className="flex w-full items-center justify-center gap-1.5 rounded-sm bg-amber-600 py-2 font-mono text-xs font-semibold text-black hover:bg-amber-500 disabled:opacity-50">
              <Plus className="h-3.5 w-3.5" /> Build Dataset
            </button>
          </form>

          <div className="space-y-2.5 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">Public LiDAR Benchmarks</div>
            {catalog.map((c) => (
              <div key={c.id} className="flex items-start justify-between gap-3 rounded-sm border border-[#222225] bg-[#111113] p-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-zinc-100">{c.name}</span>
                    <span className="rounded-sm border border-[#2e2e33] bg-black px-1.5 py-0.5 font-mono text-[10px] text-amber-400">{c.point_count_label}</span>
                  </div>
                  <p className="text-[11px] text-zinc-400">{c.description}</p>
                </div>
                <button onClick={() => void handleImportPublic(c.id)} disabled={busy} className="flex shrink-0 items-center gap-1 rounded-sm border border-[#323238] bg-[#18181b] px-2.5 py-1.5 font-mono text-[10px] font-medium text-zinc-200 hover:border-amber-600/60 hover:text-amber-400 disabled:opacity-50">
                  <DownloadCloud className="h-3.5 w-3.5" /> Import Split
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="space-y-3">
          <h2 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">Registered Datasets ({datasets.length})</h2>
          <div className="grid gap-4 md:grid-cols-2">
            {datasets.map((ds) => {
              const distData = Object.entries(ds.class_distribution || {}).map(([cid, count]) => ({ name: CLASS_BY_ID[Number(cid)]?.name || `C${cid}`, count }));
              return (
                <div key={ds.id} className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
                  <div className="flex items-start justify-between">
                    <div>
                      <div className="text-sm font-semibold text-zinc-100">{ds.name}</div>
                      <div className="mt-0.5 text-xs text-zinc-500">{ds.description}</div>
                      <div className="mt-2 flex gap-1.5 font-mono text-[10px]">
                        <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 tabular-nums text-amber-400">{formatNumber(ds.total_points)} pts</span>
                        <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 text-zinc-300">
                          {Math.round(ds.train_ratio * 100)}/{Math.round(ds.val_ratio * 100)}/{Math.round(ds.test_ratio * 100)} split
                        </span>
                        <span className="rounded-sm border border-[#222225] bg-[#111113] px-2 py-0.5 uppercase text-zinc-400">{ds.source_type}</span>
                      </div>
                    </div>
                    <button onClick={async () => { await api.deleteDataset(ds.id); await loadAll(); }} className="rounded-sm p-1.5 text-zinc-500 hover:bg-[#18181b] hover:text-rose-400">
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  {distData.length > 0 && (
                    <div className="mt-3 h-36 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={distData}>
                          <XAxis dataKey="name" stroke="#71717a" fontSize={10} />
                          <YAxis stroke="#71717a" fontSize={10} />
                          <Tooltip contentStyle={{ backgroundColor: "#0a0a0a", borderColor: "#323238", fontSize: "11px" }} />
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

export default function DatasetsPage() {
  return (
    <PrivateWorkspaceGate title="Datasets">
      <DatasetsContent />
    </PrivateWorkspaceGate>
  );
}
