"use client";

import React, { useEffect, useMemo, useState } from "react";
import { ArrowRight, CheckCircle2, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { SurvLogoMark } from "@/components/brand/SurvLogoMark";
import { GoogleSignInButton } from "@/components/viewer/GoogleSignInButton";
import { shouldUseStaticDemoOnly } from "@/lib/api";
import { deriveWorkspaceName, useCollabStore, UserRole } from "@/stores/collabStore";
import { useDemoCadStore } from "@/stores/demoCadStore";
import { useViewerStore } from "@/stores/viewerStore";

export function WorkspaceSignupModal() {
  const c = useCollabStore(
    useShallow((s) => ({
      signupModalOpen: s.signupModalOpen,
      signupModalMode: s.signupModalMode,
      authError: s.authError,
      authBusy: s.authBusy,
      googleClientId: s.googleClientId,
      openSignupModal: s.openSignupModal,
      closeSignupModal: s.closeSignupModal,
      signInWithGoogleCredential: s.signInWithGoogleCredential,
      completeWorkspaceSignup: s.completeWorkspaceSignup,
    }))
  );

  const [email, setEmail] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [workspaceInput, setWorkspaceInput] = useState("");
  const [role, setRole] = useState<UserRole>("owner");
  const [password, setPassword] = useState("");
  const [isStaticOnly, setIsStaticOnly] = useState(true);

  useEffect(() => {
    setIsStaticOnly(shouldUseStaticDemoOnly());
  }, []);

  useEffect(() => {
    if (!c.signupModalOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") c.closeSignupModal();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [c.signupModalOpen, c.closeSignupModal]);

  const wsPlaceholder = useMemo(() => {
    if (email.includes("@")) return deriveWorkspaceName(email, displayName || "Survey");
    return "Peak Survey Workspace";
  }, [email, displayName]);

  if (!c.signupModalOpen) return null;

  const ensureIntersectionReady = async () => {
    const v = useViewerStore.getState();
    if (!v.activePointCloud) {
      await useDemoCadStore.getState().switchDemoTile("co_intersection");
    } else if (v.spatialIndex) {
      const [bMin, bMax] = [v.spatialIndex.boundsMin, v.spatialIndex.boundsMax];
      v.focusOnBounds(
        [(bMin[0] + bMax[0]) * 0.5, (bMin[1] + bMax[1]) * 0.5, (bMin[2] + bMax[2]) * 0.5],
        Math.max(14, v.spatialIndex.diagonal * 0.36)
      );
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await c.completeWorkspaceSignup({
      email,
      displayName: c.signupModalMode === "login" ? email.split("@")[0] : displayName,
      workspaceName: workspaceInput,
      role,
      password: isStaticOnly ? undefined : password,
      mode: c.signupModalMode,
    });
    if (ok) {
      setPassword("");
      await ensureIntersectionReady();
    }
  };

  const handleGoogle = async (credential: string) => {
    const ok = await c.signInWithGoogleCredential(credential);
    if (ok) {
      await ensureIntersectionReady();
    }
  };

  const isSignup = c.signupModalMode === "signup";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm sm:p-6"
      onClick={(e) => {
        if (e.target === e.currentTarget) c.closeSignupModal();
      }}
    >
      <div className="relative grid max-h-[92vh] w-full max-w-3xl overflow-y-auto rounded-2xl border border-[#323238] bg-[#0B0E13] text-zinc-100 shadow-2xl md:grid-cols-12 md:overflow-hidden">
        <button
          type="button"
          onClick={c.closeSignupModal}
          aria-label="Close workspace signup"
          className="absolute top-3 right-3 z-10 rounded-lg border border-white/10 bg-[#14171F]/90 p-1.5 text-zinc-400 transition-colors hover:border-white/30 hover:text-white"
        >
          <X className="h-4 w-4" />
        </button>

        {/* Left Column: Branded Workspace Preview */}
        <div className="flex flex-col justify-between border-b border-white/10 bg-[#FAF8F4] p-5 text-[#141210] md:col-span-5 md:border-r md:border-b-0 md:p-6">
          <div>
            <div className="flex items-center gap-2">
              <SurvLogoMark className="h-6 w-auto text-[#141210]" strokeWidth={11} />
              <span className="text-sm font-bold tracking-tight">surv.ai</span>
              <span className="rounded-full border border-[#EB5E28]/35 bg-[#FDEAE2] px-2 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wider text-[#EB5E28]">
                Workspace
              </span>
            </div>

            <div className="mt-4 overflow-hidden rounded-xl border border-[#DCD6CC] bg-white shadow-sm">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src="/demo/co_intersection_topo_sheet.jpg"
                alt="Preloaded Colorado Springs signalized intersection topographic survey sheet"
                className="aspect-[16/10] w-full object-cover"
              />
              <div className="border-t border-[#ECE6DC] bg-[#F3EFE7] px-2.5 py-1.5 font-mono text-[9px] font-medium text-[#57534E]">
                Preloaded: Signalized Intersection · 3D Cloud + Shaded Topo
              </div>
            </div>

            <h2 className="mt-4 text-lg font-bold tracking-tight text-[#141210] sm:text-xl">
              Your intersection is ready to inspect.
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[#57534E]">
              Spin up a named workspace to inspect the live 3D intersection, switch units, and export clean CAD deliverables.
            </p>
          </div>

          <ul className="mt-4 space-y-2 text-[11px] text-[#3F3B36]">
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#EB5E28]" />
              <span>Shaded surfaces, curbs, crosswalks &amp; contours preloaded</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#EB5E28]" />
              <span>Role-based multiplayer presence &amp; AI co-labeling review</span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#EB5E28]" />
              <span>R2018 DXF export (ft, US ft, m) or request your own .LAS/.LAZ</span>
            </li>
          </ul>
        </div>

        {/* Right Column: Sign-Up / Sign-In Form */}
        <div className="flex flex-col justify-center p-5 sm:p-6 md:col-span-7">
          <div className="mb-4 inline-flex w-fit rounded-lg border border-white/10 bg-[#14171F] p-0.5 font-mono text-[11px]">
            <button
              type="button"
              onClick={() => c.openSignupModal("signup")}
              className={`rounded-md px-3 py-1.5 font-semibold transition-colors ${
                isSignup ? "bg-[#EB5E28] text-white" : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              Create workspace
            </button>
            <button
              type="button"
              onClick={() => c.openSignupModal("login")}
              className={`rounded-md px-3 py-1.5 font-semibold transition-colors ${
                !isSignup ? "bg-[#EB5E28] text-white" : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              Sign in
            </button>
          </div>

          <h3 className="text-base font-bold tracking-tight text-white">
            {isSignup ? "Launch your free survey workspace" : "Welcome back to surv.ai"}
          </h3>
          <p className="mt-1 text-xs text-zinc-400">
            {isSignup
              ? "No credit card required. Opens the signalized intersection immediately."
              : "Sign in to return to your saved workspace and intersection review."}
          </p>

          {c.googleClientId && (
            <div className="mt-4">
              <GoogleSignInButton clientId={c.googleClientId} onCredential={handleGoogle} />
              <div className="my-4 flex items-center gap-3 font-mono text-[10px] uppercase tracking-wider text-zinc-500">
                <span className="h-px flex-1 bg-white/10" />
                <span>or continue with work email</span>
                <span className="h-px flex-1 bg-white/10" />
              </div>
            </div>
          )}

          <form onSubmit={handleSubmit} className={`space-y-3 ${c.googleClientId ? "" : "mt-4"}`}>
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                Work email
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@firm.com"
                className="w-full rounded-lg border border-[#323238] bg-[#14171F] px-3 py-2 text-xs text-white placeholder-zinc-500 outline-none focus:border-[#EB5E28]"
              />
            </div>

            {isSignup && (
              <>
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Full name
                    </label>
                    <input
                      type="text"
                      required
                      value={displayName}
                      onChange={(e) => setDisplayName(e.target.value)}
                      placeholder="Alex Rivera"
                      className="w-full rounded-lg border border-[#323238] bg-[#14171F] px-3 py-2 text-xs text-white placeholder-zinc-500 outline-none focus:border-[#EB5E28]"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Role
                    </label>
                    <select
                      value={role}
                      onChange={(e) => setRole(e.target.value as UserRole)}
                      className="w-full rounded-lg border border-[#323238] bg-[#14171F] px-3 py-2 text-xs text-white outline-none focus:border-[#EB5E28]"
                    >
                      <option value="owner">Owner / PLS</option>
                      <option value="drafter">Survey Drafter</option>
                      <option value="admin">Admin</option>
                      <option value="viewer">Viewer</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                    Firm / workspace name <span className="normal-case text-zinc-500">(optional)</span>
                  </label>
                  <input
                    type="text"
                    value={workspaceInput}
                    onChange={(e) => setWorkspaceInput(e.target.value)}
                    placeholder={wsPlaceholder}
                    className="w-full rounded-lg border border-[#323238] bg-[#14171F] px-3 py-2 text-xs text-white placeholder-zinc-500 outline-none focus:border-[#EB5E28]"
                  />
                </div>
              </>
            )}

            {!isStaticOnly && (
              <div>
                <label className="mb-1 block font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                  Password
                </label>
                <input
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded-lg border border-[#323238] bg-[#14171F] px-3 py-2 text-xs text-white placeholder-zinc-500 outline-none focus:border-[#EB5E28]"
                />
              </div>
            )}

            {c.authError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 font-mono text-[11px] text-rose-200">
                {c.authError}
              </div>
            )}

            <button
              type="submit"
              disabled={c.authBusy}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#EB5E28] px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition-colors hover:bg-[#d9501d] disabled:opacity-60"
            >
              <span>
                {c.authBusy
                  ? "Provisioning workspace..."
                  : isSignup
                  ? "Create workspace & open intersection"
                  : "Sign in to workspace"}
              </span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </form>

          <div className="mt-4 flex items-center justify-between gap-2 text-[11px] text-zinc-500">
            <button
              type="button"
              onClick={c.closeSignupModal}
              className="underline decoration-zinc-600 underline-offset-2 transition-colors hover:text-zinc-200"
            >
              Skip for now and browse as guest
            </button>
            <span className="hidden font-mono text-[10px] text-zinc-600 sm:inline">
              No install · ft · US ft · m
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
