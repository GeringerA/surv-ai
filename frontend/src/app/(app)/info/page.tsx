"use client";

import React, { useEffect, useState } from "react";
import { Check, Copy, Cpu, Database, ExternalLink, GitBranch, Info, KeyRound, RefreshCw, Save, Trash2 } from "lucide-react";

import { SmallBtn } from "@/components/ui/Mini";
import { PrivateWorkspaceGate } from "@/components/ui/PrivateWorkspaceGate";
import { api, SystemInfoDTO } from "@/lib/api";
import { formatNumber } from "@/lib/utils";

function InfoContent() {
  const [info, setInfo] = useState<SystemInfoDTO | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const [wbKeyInput, setWbKeyInput] = useState("");
  const [wbProject, setWbProject] = useState("survai-lidar");
  const [wbEntity, setWbEntity] = useState("");
  const [wbMode, setWbMode] = useState<"online" | "offline" | "disabled">("online");
  const [wbSaving, setWbSaving] = useState(false);
  const [wbMsg, setWbMsg] = useState<string | null>(null);

  const applyInfo = (data: SystemInfoDTO) => {
    setInfo(data);
    setWbProject(data.wandb.project || "survai-lidar");
    setWbEntity(data.wandb.entity || "");
    const m = data.wandb.mode;
    setWbMode(m === "offline" || m === "disabled" ? m : "online");
  };

  const loadInfo = async () => {
    setLoading(true);
    setError(null);
    try { applyInfo(await api.getSystemInfo()); } catch (err) { setError(err instanceof Error ? err.message : String(err)); } finally { setLoading(false); }
  };

  useEffect(() => {
    let active = true;
    api.getSystemInfo().then((d) => active && applyInfo(d)).catch((e) => active && setError(e instanceof Error ? e.message : String(e))).finally(() => active && setLoading(false));
    return () => { active = false; };
  }, []);

  const updateWb = async (patch: Parameters<typeof api.updateWandbSettings>[0], okMsg: string) => {
    setWbSaving(true);
    setWbMsg(null);
    try {
      const updated = await api.updateWandbSettings(patch);
      setInfo((prev) => (prev ? { ...prev, wandb: updated } : prev));
      setWbMsg(okMsg);
      return true;
    } catch (err) {
      setWbMsg(`Error: ${err instanceof Error ? err.message : String(err)}`);
      return false;
    } finally {
      setWbSaving(false);
    }
  };

  const handleCopySnapshot = async () => {
    if (!info) return;
    await navigator.clipboard.writeText([
      `${info.app_name} v${info.app_version}`,
      `Git: ${info.git.branch}@${info.git.commit}${info.git.dirty ? ` (+${info.git.uncommitted_count} modified)` : " (clean)"}`,
      `Hardware: ${info.hardware.gpu_name || "CPU"} (${info.hardware.gpu_vram_gb ?? 0} GB VRAM) | ${info.hardware.cpu_count} CPUs | Python ${info.hardware.python_version}`,
      `Stack: torch=${info.packages.torch}, open3d=${info.packages.open3d}, torch-pointcloud=${info.packages.torch_pointcloud}, wandb=${info.packages.wandb}`,
    ].join("\n"));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="h-full overflow-y-auto bg-black p-5 text-zinc-200">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#222225] pb-3">
          <div>
            <h1 className="flex items-center gap-2 font-mono text-base font-bold tracking-wide text-zinc-100">
              <Info className="h-4 w-4 text-amber-500" /> SYSTEM INFO &amp; EXPERIMENTS
            </h1>
            <p className="mt-0.5 text-xs text-zinc-500">Build version, Git revision, GPU runtime stack, and Weights &amp; Biases configuration.</p>
          </div>
          <div className="flex items-center gap-2">
            <SmallBtn onClick={handleCopySnapshot} disabled={!info} className="px-3 py-1.5 text-xs">
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />} {copied ? "Copied!" : "Copy Snapshot"}
            </SmallBtn>
            <SmallBtn onClick={() => void loadInfo()} disabled={loading} className="px-3 py-1.5 text-xs">
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
            </SmallBtn>
          </div>
        </div>

        {error && <div className="rounded-sm border border-rose-500/40 bg-rose-950/30 p-3 font-mono text-xs text-rose-300">Failed loading /api/info: {error}</div>}

        {info && (
          <>
            <div className="grid gap-3 md:grid-cols-3">
              <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
                <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">Application Build</div>
                <div className="mt-1 flex items-baseline gap-2 font-mono">
                  <span className="text-2xl font-bold text-amber-400">v{info.app_version}</span>
                  <span className="text-xs text-zinc-400">{info.app_name}</span>
                </div>
                <div className="mt-2 font-mono text-[10px] text-zinc-500">Started: {new Date(info.server_started_at).toLocaleString()}</div>
              </div>

              <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
                <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  <span className="flex items-center gap-1"><GitBranch className="h-3 w-3 text-amber-500" /> Git Revision</span>
                  <span className={`rounded-sm px-1.5 py-0.5 text-[9px] font-semibold ${info.git.dirty ? "bg-amber-500/15 text-amber-300" : "bg-emerald-500/15 text-emerald-300"}`}>
                    {info.git.dirty ? `${info.git.uncommitted_count} modified` : "clean"}
                  </span>
                </div>
                <div className="mt-1 flex items-center gap-2 font-mono text-lg font-bold text-zinc-100">
                  <span>{info.git.branch}</span><span className="text-zinc-600">@</span>
                  <span className="rounded-sm bg-[#16161a] px-2 py-0.5 text-sm text-cyan-300">{info.git.commit}</span>
                </div>
                <div className="mt-2 truncate font-mono text-[10px] text-zinc-500">{info.git.last_commit_message || "No commit message"}</div>
              </div>

              <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
                <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                  <span className="flex items-center gap-1"><Cpu className="h-3 w-3 text-emerald-400" /> Compute Runtime</span>
                  <span className={`rounded-sm px-1.5 py-0.5 text-[9px] font-semibold uppercase ${info.hardware.cuda_available ? "bg-emerald-500/15 text-emerald-300" : "bg-zinc-800 text-zinc-400"}`}>
                    {info.hardware.device}
                  </span>
                </div>
                <div className="mt-1 truncate font-mono text-sm font-semibold text-zinc-100">{info.hardware.gpu_name || "CPU Compute Mode"}</div>
                <div className="mt-2 font-mono text-[10px] text-zinc-400">
                  {info.hardware.gpu_vram_gb ? `${info.hardware.gpu_vram_gb} GB VRAM • ` : ""}{info.hardware.cpu_count} threads • Python {info.hardware.python_version}
                </div>
              </div>
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <form
                onSubmit={async (e) => {
                  e.preventDefault();
                  if (await updateWb({ api_key: wbKeyInput.trim() || undefined, project: wbProject.trim() || "survai-lidar", entity: wbEntity.trim(), mode: wbMode }, "Saved Weights & Biases settings.")) {
                    setWbKeyInput("");
                  }
                }}
                className="space-y-3 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4"
              >
                <div className="flex items-center justify-between border-b border-[#222225] pb-2.5">
                  <div>
                    <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
                      <KeyRound className="h-3.5 w-3.5 text-amber-500" /> Weights &amp; Biases (W&amp;B)
                    </div>
                    <p className="mt-0.5 text-[11px] text-zinc-500">Sync PyTorch &amp; transfer-learning metrics, per-class IoU, and checkpoints.</p>
                  </div>
                  <span className={`rounded-sm px-2 py-0.5 font-mono text-[10px] font-semibold ${!info.wandb.installed ? "bg-rose-500/15 text-rose-300" : info.wandb.has_api_key ? "bg-emerald-500/15 text-emerald-300" : "bg-amber-500/15 text-amber-300"}`}>
                    {!info.wandb.installed ? "Not Installed" : info.wandb.has_api_key ? `Key Active (${info.wandb.api_key_masked})` : "Offline Ready (No Key)"}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2.5 font-mono text-xs">
                  <div className="col-span-2">
                    <label className="mb-1 flex items-center justify-between text-[10px] uppercase text-zinc-400">
                      <span>W&amp;B API Key</span>
                      <a href="https://wandb.ai/authorize" target="_blank" rel="noreferrer" className="flex items-center gap-1 text-amber-400 hover:underline">
                        Get Key <ExternalLink className="h-2.5 w-2.5" />
                      </a>
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        type="password"
                        value={wbKeyInput}
                        onChange={(e) => setWbKeyInput(e.target.value)}
                        placeholder={info.wandb.has_api_key ? `Stored (${info.wandb.api_key_masked}) — paste to replace` : "Paste wandb_v1_... or leave blank for offline runs"}
                        className="flex-1 rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-amber-600"
                      />
                      {info.wandb.has_api_key && (
                        <SmallBtn tone="rose" disabled={wbSaving} onClick={() => void updateWb({ clear_api_key: true }, "Cleared stored W&B API key.")} title="Clear stored API key">
                          <Trash2 className="h-3.5 w-3.5" />
                        </SmallBtn>
                      )}
                    </div>
                  </div>
                  {[
                    ["Default Project", wbProject, setWbProject, "survai-lidar"],
                    ["Entity / Team (Optional)", wbEntity, setWbEntity, "personal or team slug"],
                  ].map(([lbl, val, setVal, ph]) => (
                    <div key={String(lbl)}>
                      <label className="mb-1 block text-[10px] uppercase text-zinc-400">{String(lbl)}</label>
                      <input value={String(val)} onChange={(e) => (setVal as (v: string) => void)(e.target.value)} placeholder={String(ph)} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-amber-600" />
                    </div>
                  ))}
                  <div className="col-span-2">
                    <label className="mb-1 block text-[10px] uppercase text-zinc-400">Default Logging Mode</label>
                    <select value={wbMode} onChange={(e) => setWbMode(e.target.value as "online" | "offline" | "disabled")} className="w-full rounded-sm border border-[#323238] bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-100 outline-none focus:border-amber-600">
                      <option value="online">Online (Cloud wandb.ai; falls back to offline if no key)</option>
                      <option value="offline">Offline (Save locally under backend/data/wandb)</option>
                      <option value="disabled">Disabled</option>
                    </select>
                  </div>
                </div>

                <div className="flex items-center justify-between pt-1">
                  <span className="truncate font-mono text-[10px] text-zinc-500">wandb v{info.wandb.version || "—"} • {info.wandb.wandb_dir}</span>
                  <button type="submit" disabled={wbSaving} className="flex items-center gap-1.5 rounded-sm bg-amber-600 px-3 py-1.5 font-mono text-xs font-semibold text-black hover:bg-amber-500 disabled:opacity-50">
                    <Save className="h-3.5 w-3.5" /> {wbSaving ? "Saving..." : "Save W&B"}
                  </button>
                </div>
                {wbMsg && <div className="font-mono text-[11px] text-emerald-400">{wbMsg}</div>}
              </form>

              <div className="space-y-4 rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
                <div>
                  <div className="mb-2.5 flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-zinc-200">
                    <Database className="h-3.5 w-3.5 text-amber-500" /> Workspace Inventory
                  </div>
                  <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                    {[
                      ["Point Clouds", info.workspace.point_clouds],
                      ["Datasets", info.workspace.datasets],
                      ["Trained Models", info.workspace.trained_models],
                      ["HF Models", info.workspace.hf_models],
                      ["CAD Features", info.workspace.annotations],
                      ["Inference Jobs", info.workspace.inference_jobs],
                    ].map(([label, val]) => (
                      <div key={String(label)} className="rounded-sm border border-[#222225] bg-[#111113] p-2.5">
                        <div className="text-[10px] text-zinc-500">{label}</div>
                        <div className="mt-0.5 text-base font-bold text-zinc-100">{formatNumber(Number(val))}</div>
                      </div>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="mb-2 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">Active Backend Capabilities</div>
                  <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                    {Object.entries(info.capabilities).map(([cap, ok]) => (
                      <span key={cap} className={`rounded-sm border px-2 py-0.5 ${ok ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300" : "border-zinc-700 bg-zinc-900 text-zinc-500"}`}>
                        {ok ? "✓" : "×"} {cap.replace(/_/g, " ")}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4">
              <div className="mb-3 flex items-center justify-between font-mono text-xs font-semibold uppercase tracking-wider text-zinc-300">
                <span>ML &amp; Point-Cloud Library Versions</span>
                <span className="text-[10px] font-normal text-zinc-500">ONNX Providers: {info.onnx_providers.join(", ") || "CPU"}</span>
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-xs sm:grid-cols-5">
                {Object.entries(info.packages).map(([pkg, ver]) => (
                  <div key={pkg} className="rounded-sm border border-[#222225] bg-[#111113] px-3 py-2">
                    <div className="text-[10px] text-zinc-500">{pkg}</div>
                    <div className="mt-0.5 truncate font-semibold text-zinc-100">{ver || "not installed"}</div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export default function InfoPage() {
  return (
    <PrivateWorkspaceGate title="System Info">
      <InfoContent />
    </PrivateWorkspaceGate>
  );
}
