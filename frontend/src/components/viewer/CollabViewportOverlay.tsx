"use client";

import React from "react";
import { Bot, Check, ChevronDown, ChevronUp, Crosshair, Lock, Move, Shield, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { useCollabStore } from "@/stores/collabStore";
import { useLabelStore } from "@/stores/labelStore";
import { useViewerStore } from "@/stores/viewerStore";

export function CollabViewportOverlay() {
  const c = useCollabStore(
    useShallow((s) => ({
      participants: s.participants,
      followingId: s.followingId,
      setFollowingId: s.setFollowingId,
      proposals: s.proposals,
      activeProposalId: s.activeProposalId,
      setActiveProposalId: s.setActiveProposalId,
      proposalTrayOpen: s.proposalTrayOpen,
      setProposalTrayOpen: s.setProposalTrayOpen,
      resolveProposal: s.resolveProposal,
      can: s.can,
    }))
  );

  const followed = c.participants.find((p) => p.session_id === c.followingId) || null;
  const pending = c.proposals.filter((p) => p.status === "pending");
  const canReview = c.can("review_agent_proposal");
  const canLock = c.can("approve_geometry");

  const focusProposal = (id: string) => {
    const prop = c.proposals.find((p) => p.id === id);
    if (!prop) return;
    c.setActiveProposalId(id);
    c.setFollowingId(null);
    const verts = prop.proposed_geometry?.vertices;
    if (!verts || verts.length === 0) return;
    const cx = verts.reduce((acc, v) => acc + v[0], 0) / verts.length;
    const cy = verts.reduce((acc, v) => acc + v[1], 0) / verts.length;
    const cz = verts.reduce((acc, v) => acc + v[2], 0) / verts.length;
    useViewerStore.getState().focusOnBounds([cx, cy, cz], 4.5);
  };

  const adjustProposalInCad = async (id: string) => {
    const prop = c.proposals.find((p) => p.id === id);
    if (!prop) return;
    await c.resolveProposal(id, "adjusted", false);
    useViewerStore.getState().setActiveTool("cad_edit");
    useLabelStore.getState().selectGeometry(`ai-prop-${prop.id}`);
  };

  return (
    <>
      {/* Subtle inset edge vignette when following a teammate or AI agent (Mach9-style presence cue) */}
      {followed && (
        <div
          className="pointer-events-none absolute inset-0 z-20 transition-opacity"
          style={{
            boxShadow: `inset 0 0 0 2px ${followed.color}99, inset 0 0 38px ${followed.color}33`,
          }}
        />
      )}

      {/* Top-center floating Follow Banner */}
      {followed && (
        <div className="pointer-events-auto absolute top-3 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-full border bg-[#0B0E13]/92 px-3 py-1 font-mono text-[11px] text-zinc-100 shadow-xl backdrop-blur-md" style={{ borderColor: followed.color }}>
          <span className="h-2 w-2 animate-pulse rounded-full" style={{ backgroundColor: followed.color }} />
          <span className="font-semibold">Following {followed.name}</span>
          <span className="hidden text-[10px] text-zinc-400 sm:inline">· {followed.status_text}</span>
          <button
            type="button"
            onClick={() => c.setFollowingId(null)}
            className="ml-1 rounded-full border border-white/20 bg-white/10 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-white/20"
          >
            Stop
          </button>
        </div>
      )}

      {/* Agentic CNN Co-Labeling Tray (bottom-left above status bar) */}
      <div className="pointer-events-auto absolute bottom-3 left-3 z-30 w-[calc(100%-1.5rem)] max-w-xs sm:w-80">
        {!c.proposalTrayOpen ? (
          <button
            type="button"
            onClick={() => c.setProposalTrayOpen(true)}
            className="flex items-center gap-2 rounded-full border border-[#EB5E28]/60 bg-[#0B0E13]/92 px-3 py-1.5 font-mono text-[10px] font-semibold text-zinc-100 shadow-lg backdrop-blur-md transition-colors hover:border-[#EB5E28]"
          >
            <Bot className="h-3.5 w-3.5 text-[#EB5E28]" />
            <span>Gen-9 Agent</span>
            <span className="rounded-full bg-[#EB5E28] px-1.5 py-px text-[9px] font-bold text-white">
              {pending.length}
            </span>
            <span className="text-zinc-400">CNN adjustments</span>
            <ChevronUp className="h-3 w-3 text-zinc-400" />
          </button>
        ) : (
          <div className="overflow-hidden rounded-lg border border-[#323238] bg-[#0B0E13]/95 text-xs text-zinc-200 shadow-2xl backdrop-blur-md">
            <div className="flex items-center justify-between border-b border-[#222225] px-3 py-2 font-mono text-[10px]">
              <div className="flex items-center gap-1.5 font-bold text-zinc-100">
                <Bot className="h-3.5 w-3.5 text-[#EB5E28]" />
                <span>AGENTIC CNN REVIEW</span>
                <span className="rounded bg-[#EB5E28]/20 px-1.5 py-px text-[9px] text-[#EB5E28]">
                  {pending.length} pending
                </span>
              </div>
              <button
                type="button"
                onClick={() => c.setProposalTrayOpen(false)}
                className="rounded-sm p-0.5 text-zinc-400 hover:text-zinc-100"
              >
                <ChevronDown className="h-3.5 w-3.5" />
              </button>
            </div>

            {!canReview && (
              <div className="flex items-center gap-1.5 border-b border-[#222225] bg-[#18181b] px-3 py-1.5 font-mono text-[10px] text-amber-300">
                <Shield className="h-3 w-3 shrink-0" />
                <span>Read-only role — switch to Drafter/PLS to review</span>
              </div>
            )}

            <div className="max-h-60 divide-y divide-[#222225] overflow-y-auto">
              {pending.length === 0 ? (
                <div className="px-3 py-4 text-center font-mono text-[10px] text-zinc-400">
                  All CNN adjustments reviewed.
                </div>
              ) : (
                pending.map((p) => {
                  const selected = c.activeProposalId === p.id;
                  return (
                    <div
                      key={p.id}
                      onClick={() => focusProposal(p.id)}
                      className={`cursor-pointer space-y-1.5 px-3 py-2.5 transition-colors ${
                        selected ? "bg-[#EB5E28]/10" : "hover:bg-white/5"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[11px] font-bold text-zinc-100">{p.label}</span>
                        <span className="rounded bg-emerald-500/15 px-1.5 py-px font-mono text-[9px] font-semibold text-emerald-300">
                          {Math.round(p.confidence * 100)}%
                        </span>
                      </div>
                      <p className="text-[10px] leading-snug text-zinc-400">{p.rationale}</p>
                      <div className="flex flex-wrap items-center gap-1 pt-0.5 font-mono text-[10px]">
                        <button
                          type="button"
                          onClick={(e) => { e.stopPropagation(); focusProposal(p.id); }}
                          className="flex items-center gap-1 rounded border border-[#323238] bg-[#141416] px-1.5 py-0.5 text-zinc-200 hover:border-zinc-400"
                        >
                          <Crosshair className="h-2.5 w-2.5" /> Focus
                        </button>
                        <button
                          type="button"
                          disabled={!canReview}
                          onClick={(e) => { e.stopPropagation(); void c.resolveProposal(p.id, "accepted", false); }}
                          className="flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-35"
                        >
                          <Check className="h-2.5 w-2.5" /> Accept
                        </button>
                        <button
                          type="button"
                          disabled={!canReview}
                          onClick={(e) => { e.stopPropagation(); void adjustProposalInCad(p.id); }}
                          className="flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/15 px-1.5 py-0.5 text-sky-300 hover:bg-sky-500/25 disabled:opacity-35"
                        >
                          <Move className="h-2.5 w-2.5" /> Adjust
                        </button>
                        {canLock && (
                          <button
                            type="button"
                            onClick={(e) => { e.stopPropagation(); void c.resolveProposal(p.id, "accepted", true); }}
                            title="Approve & Lock (PLS Reviewer+)"
                            className="flex items-center gap-1 rounded border border-[#EB5E28]/50 bg-[#EB5E28]/15 px-1.5 py-0.5 text-[#EB5E28] hover:bg-[#EB5E28]/25"
                          >
                            <Lock className="h-2.5 w-2.5" /> Lock
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={!canReview}
                          onClick={(e) => { e.stopPropagation(); void c.resolveProposal(p.id, "rejected", false); }}
                          className="ml-auto flex items-center rounded border border-[#323238] px-1 py-0.5 text-zinc-400 hover:border-rose-500/60 hover:text-rose-400 disabled:opacity-35"
                          title="Reject proposal"
                        >
                          <X className="h-2.5 w-2.5" />
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
