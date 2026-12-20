"use client";

import React, { useState } from "react";
import { Bot, Check, Eye, EyeOff, Lock, LogOut, Shield, Users, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";

import { GoogleSignInButton } from "@/components/viewer/GoogleSignInButton";
import {
  PermissionKey,
  ROLE_META,
  ROLE_PERMISSIONS,
  useCollabStore,
  UserRole,
} from "@/stores/collabStore";

const HUMAN_ROLES: UserRole[] = ["owner", "admin", "pls_reviewer", "drafter", "viewer"];
const PERM_LABELS: Record<PermissionKey, string> = {
  read: "Inspect scans & measurements",
  presence: "Share live cursor & camera",
  follow_camera: "Follow teammate / AI view",
  edit_geometry: "Edit 3D CAD vectors",
  edit_labels: "Paint & relabel point classes",
  review_agent_proposal: "Accept / adjust CNN proposals",
  export_cad: "Export DXF & GeoJSON",
  approve_geometry: "Approve & stamp linework",
  lock_geometry: "Lock approved layers",
  signoff_qa: "Sign off survey QA",
  manage_members: "Manage accounts & roles",
  manage_training: "Run model training sweeps",
  delete_resources: "Delete scans & datasets",
  manage_org: "Organization billing & SSO",
  propose_cnn_edit: "Propose CNN edits (agent)",
};

function initials(name: string): string {
  const parts = name.trim().split(/\s+/).slice(0, 2);
  return parts.map((p) => p[0]?.toUpperCase() || "").join("") || "U";
}

export function CollabPresenceBar() {
  const c = useCollabStore(
    useShallow((s) => ({
      currentUser: s.currentUser,
      hasSignedUp: s.hasSignedUp,
      authMode: s.authMode,
      authError: s.authError,
      authBusy: s.authBusy,
      token: s.token,
      googleClientId: s.googleClientId,
      signInWithGoogleCredential: s.signInWithGoogleCredential,
      teamMembers: s.teamMembers,
      participants: s.participants,
      presenceVisible: s.presenceVisible,
      followingId: s.followingId,
      accountModalOpen: s.accountModalOpen,
      setAccountModalOpen: s.setAccountModalOpen,
      togglePresenceVisible: s.togglePresenceVisible,
      setFollowingId: s.setFollowingId,
      setDemoRole: s.setDemoRole,
      login: s.login,
      register: s.register,
      logout: s.logout,
      updateMemberRole: s.updateMemberRole,
      can: s.can,
    }))
  );

  const [tab, setTab] = useState<"account" | "team">("account");
  const [authFormMode, setAuthFormMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");

  const roleMeta = ROLE_META[c.currentUser.global_role];
  const activePerms = ROLE_PERMISSIONS[c.currentUser.global_role] || [];

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok =
      authFormMode === "login"
        ? await c.login(email, password)
        : await c.register(email, password, displayName);
    if (ok) {
      setPassword("");
    }
  };

  return (
    <>
      <div className="flex shrink-0 items-center gap-1.5">
        {/* Live multiplayer avatar stack (click any avatar to follow their view) */}
        <div className="hidden items-center sm:flex">
          <div className="flex items-center -space-x-1.5">
            {c.participants.slice(0, 4).map((p) => {
              const isFollowing = c.followingId === p.session_id;
              return (
                <button
                  key={p.session_id}
                  type="button"
                  onClick={() => c.setFollowingId(isFollowing ? null : p.session_id)}
                  title={`${isFollowing ? "Stop following" : "Follow"} ${p.name} — ${p.status_text}`}
                  className={`relative flex h-6 w-6 items-center justify-center rounded-full border-2 font-mono text-[9px] font-bold text-white transition-transform hover:z-10 hover:scale-110 ${
                    isFollowing ? "z-10 ring-2 ring-[#EB5E28]" : ""
                  }`}
                  style={{
                    backgroundColor: p.is_agent ? "#141210" : p.color,
                    borderColor: isFollowing ? "#EB5E28" : "#0a0a0a",
                  }}
                >
                  {p.is_agent ? <Bot className="h-3 w-3 text-[#EB5E28]" /> : initials(p.name)}
                  <span
                    className="absolute -right-0.5 -bottom-0.5 h-2 w-2 rounded-full border border-[#0a0a0a]"
                    style={{ backgroundColor: p.is_agent ? "#EB5E28" : "#10b981" }}
                  />
                </button>
              );
            })}
          </div>
          <button
            type="button"
            onClick={c.togglePresenceVisible}
            title={c.presenceVisible ? "Hide 3D teammate cursors" : "Show 3D teammate cursors"}
            className="ml-1 rounded-sm p-1 text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100"
          >
            {c.presenceVisible ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
          </button>
        </div>

        {/* Active RBAC Account / Team button */}
        <button
          type="button"
          onClick={() => c.setAccountModalOpen(true)}
          className="flex shrink-0 items-center gap-1.5 rounded-sm border border-[#323238] bg-[#141416] px-2 py-1 font-mono text-[10px] font-semibold text-zinc-200 transition-colors hover:border-[#EB5E28]/70"
        >
          {c.currentUser.avatar_url ? (
            <img
              src={c.currentUser.avatar_url}
              alt={c.currentUser.display_name}
              referrerPolicy="no-referrer"
              className="h-3.5 w-3.5 rounded-full object-cover"
            />
          ) : (
            <Shield className="h-3 w-3" style={{ color: roleMeta.color }} />
          )}
          <span className="hidden md:inline">
            {c.hasSignedUp ? c.currentUser.display_name.split(/\s+/)[0] : roleMeta.short}
          </span>
          <span className="hidden text-zinc-500 xl:inline">
            {c.hasSignedUp ? `· ${roleMeta.short}` : "· Team"}
          </span>
        </button>
      </div>

      {/* Account, Role-Based Access Control & Team Modal */}
      {c.accountModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-xs">
          <div className="flex max-h-[88vh] w-full max-w-2xl flex-col overflow-hidden rounded-sm border border-[#323238] bg-[#0a0a0a] text-xs text-zinc-200 shadow-2xl">
            <div className="flex items-center justify-between border-b border-[#222225] px-4 py-3">
              <div className="flex items-center gap-2 font-mono text-xs font-bold text-zinc-100">
                <Shield className="h-4 w-4 text-[#EB5E28]" />
                <span>ACCOUNTS, ROLES &amp; MULTIPLAYER ACCESS</span>
              </div>
              <button
                type="button"
                onClick={() => c.setAccountModalOpen(false)}
                className="rounded-sm p-1 text-zinc-400 hover:bg-[#18181b] hover:text-zinc-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex border-b border-[#222225] bg-[#111113] px-4 font-mono text-[11px]">
              <button
                type="button"
                onClick={() => setTab("account")}
                className={`border-b-2 px-3 py-2 font-semibold transition-colors ${
                  tab === "account" ? "border-[#EB5E28] text-zinc-100" : "border-transparent text-zinc-400 hover:text-zinc-200"
                }`}
              >
                My Account &amp; Role
              </button>
              <button
                type="button"
                onClick={() => setTab("team")}
                className={`flex items-center gap-1.5 border-b-2 px-3 py-2 font-semibold transition-colors ${
                  tab === "team" ? "border-[#EB5E28] text-zinc-100" : "border-transparent text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Users className="h-3.5 w-3.5" /> Team &amp; AI Agents ({c.teamMembers.length})
              </button>
            </div>

            <div className="flex-1 space-y-4 overflow-y-auto p-4">
              {tab === "account" ? (
                <>
                  {/* Current User Summary */}
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-sm border border-[#222225] bg-[#111113] p-3">
                    <div className="flex items-center gap-3">
                      {c.currentUser.avatar_url ? (
                        <img
                          src={c.currentUser.avatar_url}
                          alt={c.currentUser.display_name}
                          referrerPolicy="no-referrer"
                          className="h-9 w-9 rounded-full border border-[#323238] object-cover"
                        />
                      ) : (
                        <div
                          className="flex h-9 w-9 items-center justify-center rounded-full font-mono text-xs font-bold text-white"
                          style={{ backgroundColor: roleMeta.color }}
                        >
                          {initials(c.currentUser.display_name)}
                        </div>
                      )}
                      <div>
                        <div className="flex items-center gap-1.5 font-semibold text-zinc-100">
                          <span>{c.currentUser.display_name}</span>
                          {c.currentUser.google_linked && (
                            <span className="rounded bg-emerald-500/15 px-1.5 py-px font-mono text-[9px] font-semibold text-emerald-300">
                              GOOGLE
                            </span>
                          )}
                        </div>
                        <div className="font-mono text-[10px] text-zinc-400">{c.currentUser.email}</div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <span
                        className="rounded-sm border px-2 py-0.5 font-mono text-[10px] font-bold uppercase"
                        style={{ borderColor: roleMeta.color, color: roleMeta.color }}
                      >
                        {roleMeta.label}
                      </span>
                      {(c.token || c.currentUser.google_linked) && (
                        <button
                          type="button"
                          onClick={c.logout}
                          className="flex items-center gap-1 rounded-sm border border-[#323238] px-2 py-1 font-mono text-[10px] text-zinc-300 hover:border-rose-500 hover:text-rose-400"
                        >
                          <LogOut className="h-3 w-3" /> Sign out
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Google Identity Services (Account Kit / One Tap Button) */}
                  <div className="space-y-2 rounded-sm border border-[#222225] bg-[#111113] p-3">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Sign in with Google Account
                    </div>
                    <GoogleSignInButton
                      clientId={c.googleClientId}
                      onCredential={c.signInWithGoogleCredential}
                    />
                  </div>

                  {/* Role Switcher (interactive preview in static demo, disabled if signed into live server non-owner) */}
                  <div className="space-y-2 rounded-sm border border-[#222225] bg-[#111113] p-3">
                    <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      <span>{c.authMode === "demo" ? "Preview RBAC Role (Static Demo)" : "Active Workspace Role"}</span>
                      {c.authMode === "demo" && <span className="text-[#EB5E28]">Try Viewer vs PLS vs Owner</span>}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-5">
                      {HUMAN_ROLES.map((r) => {
                        const m = ROLE_META[r];
                        const active = c.currentUser.global_role === r;
                        return (
                          <button
                            key={r}
                            type="button"
                            disabled={c.authMode === "live" && Boolean(c.token)}
                            onClick={() => c.setDemoRole(r)}
                            className={`rounded-sm border px-2 py-1.5 text-left transition-colors disabled:opacity-50 ${
                              active
                                ? "border-[#EB5E28] bg-[#EB5E28]/15 text-zinc-100"
                                : "border-[#2a2a30] bg-[#0a0a0a] text-zinc-400 hover:border-zinc-500 hover:text-zinc-200"
                            }`}
                          >
                            <div className="font-mono text-[10px] font-bold" style={{ color: active ? m.color : undefined }}>
                              {m.short}
                            </div>
                            <div className="truncate text-[10px]">{m.label}</div>
                          </button>
                        );
                      })}
                    </div>
                    <p className="text-[11px] text-zinc-400">{roleMeta.desc}</p>
                  </div>

                  {/* Effective Permissions Matrix */}
                  <div className="space-y-2">
                    <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                      Effective Permissions ({activePerms.length})
                    </div>
                    <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                      {(Object.keys(PERM_LABELS) as PermissionKey[])
                        .filter((k) => k !== "propose_cnn_edit")
                        .map((k) => {
                          const allowed = activePerms.includes(k);
                          return (
                            <div
                              key={k}
                              className={`flex items-center gap-2 rounded-sm border px-2.5 py-1.5 font-mono text-[10px] ${
                                allowed
                                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                                  : "border-[#222225] bg-[#111113]/50 text-zinc-500"
                              }`}
                            >
                              {allowed ? <Check className="h-3 w-3 shrink-0" /> : <Lock className="h-3 w-3 shrink-0" />}
                              <span>{PERM_LABELS[k]}</span>
                            </div>
                          );
                        })}
                    </div>
                  </div>

                  {/* Live Backend Sign-In / Registration */}
                  {c.authMode === "live" && (
                    <form onSubmit={handleAuthSubmit} className="space-y-2.5 rounded-sm border border-[#222225] bg-[#111113] p-3">
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[10px] font-bold uppercase tracking-wider text-zinc-300">
                          {authFormMode === "login" ? "Sign in to Workspace" : "Create Workspace Account"}
                        </span>
                        <button
                          type="button"
                          onClick={() => setAuthFormMode((m) => (m === "login" ? "register" : "login"))}
                          className="font-mono text-[10px] text-[#EB5E28] hover:underline"
                        >
                          {authFormMode === "login" ? "Need an account?" : "Have an account?"}
                        </button>
                      </div>
                      <div className="grid gap-2 sm:grid-cols-2">
                        {authFormMode === "register" && (
                          <input
                            type="text"
                            required
                            placeholder="Display name"
                            value={displayName}
                            onChange={(e) => setDisplayName(e.target.value)}
                            className="rounded-sm border border-[#323238] bg-[#0a0a0a] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-[#EB5E28] sm:col-span-2"
                          />
                        )}
                        <input
                          type="email"
                          required
                          placeholder="name@company.com"
                          value={email}
                          onChange={(e) => setEmail(e.target.value)}
                          className="rounded-sm border border-[#323238] bg-[#0a0a0a] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-[#EB5E28]"
                        />
                        <input
                          type="password"
                          required
                          minLength={8}
                          placeholder="Password (8+ chars)"
                          value={password}
                          onChange={(e) => setPassword(e.target.value)}
                          className="rounded-sm border border-[#323238] bg-[#0a0a0a] px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:border-[#EB5E28]"
                        />
                      </div>
                      {c.authError && (
                        <div className="rounded-sm border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 font-mono text-[10px] text-rose-300">
                          {c.authError}
                        </div>
                      )}
                      <button
                        type="submit"
                        disabled={c.authBusy}
                        className="rounded-sm bg-[#EB5E28] px-4 py-1.5 font-mono text-[11px] font-bold text-white hover:bg-[#d95220] disabled:opacity-50"
                      >
                        {c.authBusy ? "Authenticating..." : authFormMode === "login" ? "Sign in" : "Create account"}
                      </button>
                    </form>
                  )}
                </>
              ) : (
                <div className="space-y-2">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
                    Active Humans &amp; AI Labeling Agents
                  </div>
                  {c.teamMembers.map((m) => {
                    const rm = ROLE_META[m.global_role];
                    const canEdit = c.can("manage_members") && !m.is_agent;
                    return (
                      <div
                        key={m.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-[#222225] bg-[#111113] px-3 py-2.5"
                      >
                        <div className="flex items-center gap-2.5">
                          <div
                            className="flex h-7 w-7 items-center justify-center rounded-full font-mono text-[10px] font-bold text-white"
                            style={{ backgroundColor: m.is_agent ? "#141210" : rm.color, border: m.is_agent ? "1px solid #EB5E28" : undefined }}
                          >
                            {m.is_agent ? <Bot className="h-3.5 w-3.5 text-[#EB5E28]" /> : initials(m.display_name)}
                          </div>
                          <div>
                            <div className="flex items-center gap-1.5 font-semibold text-zinc-100">
                              <span>{m.display_name}</span>
                              {m.is_agent && (
                                <span className="rounded bg-[#EB5E28]/20 px-1 py-px font-mono text-[9px] font-bold text-[#EB5E28]">
                                  AI AGENT
                                </span>
                              )}
                            </div>
                            <div className="font-mono text-[10px] text-zinc-500">{m.email}</div>
                          </div>
                        </div>

                        {canEdit ? (
                          <select
                            value={m.global_role}
                            onChange={(e) => void c.updateMemberRole(m.id, e.target.value as UserRole)}
                            className="rounded-sm border border-[#323238] bg-[#0a0a0a] px-2 py-1 font-mono text-[10px] font-semibold text-zinc-200 outline-none focus:border-[#EB5E28]"
                          >
                            {HUMAN_ROLES.map((r) => (
                              <option key={r} value={r}>
                                {ROLE_META[r].label}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <span
                            className="rounded-sm border px-2 py-0.5 font-mono text-[10px] font-bold uppercase"
                            style={{ borderColor: rm.color, color: rm.color }}
                          >
                            {rm.label}
                          </span>
                        )}
                      </div>
                    );
                  })}
                  {!c.can("manage_members") && (
                    <div className="rounded-sm border border-[#222225] bg-[#111113] p-2.5 font-mono text-[10px] text-zinc-400">
                      Role changes require <span className="font-semibold text-zinc-200">Owner</span> or <span className="font-semibold text-zinc-200">Admin</span> permission.
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
