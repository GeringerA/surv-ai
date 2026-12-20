"use client";

import { create } from "zustand";
import { API_BASE, GeometricAnnotationDTO, shouldUseStaticDemoOnly, WS_BASE } from "@/lib/api";
import { Vec3 } from "@/lib/spatial";
import { useLabelStore } from "@/stores/labelStore";

export type UserRole = "owner" | "admin" | "pls_reviewer" | "drafter" | "viewer" | "agent";

export type PermissionKey =
  | "read"
  | "presence"
  | "follow_camera"
  | "edit_geometry"
  | "edit_labels"
  | "review_agent_proposal"
  | "export_cad"
  | "approve_geometry"
  | "lock_geometry"
  | "signoff_qa"
  | "manage_members"
  | "manage_training"
  | "delete_resources"
  | "manage_org"
  | "propose_cnn_edit";

export const ROLE_META: Record<UserRole, { label: string; short: string; color: string; desc: string }> = {
  owner: { label: "Owner", short: "OWNER", color: "#EB5E28", desc: "Full org, RBAC, QA sign-off, and CAD edit control." },
  admin: { label: "Admin", short: "ADMIN", color: "#f59e0b", desc: "Manage team roles, training runs, and project QA." },
  pls_reviewer: { label: "PLS Reviewer", short: "PLS", color: "#10b981", desc: "Edit CAD, approve agent proposals, and lock linework." },
  drafter: { label: "Survey Drafter", short: "DRAFT", color: "#38bdf8", desc: "Edit vectors/labels, resolve CNN adjustments, export DXF." },
  viewer: { label: "Viewer", short: "VIEW", color: "#a1a1aa", desc: "Read-only inspection, measure, and follow teammate views." },
  agent: { label: "AI Agent", short: "AI", color: "#EB5E28", desc: "Automated CNN labeling actor proposing adjustments." },
};

export const ROLE_PERMISSIONS: Record<UserRole, PermissionKey[]> = {
  viewer: ["read", "follow_camera"],
  agent: ["read", "presence", "propose_cnn_edit"],
  drafter: [
    "read", "presence", "follow_camera",
    "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
  ],
  pls_reviewer: [
    "read", "presence", "follow_camera",
    "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
    "approve_geometry", "lock_geometry", "signoff_qa",
  ],
  admin: [
    "read", "presence", "follow_camera",
    "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
    "approve_geometry", "lock_geometry", "signoff_qa",
    "manage_members", "manage_training", "delete_resources",
  ],
  owner: [
    "read", "presence", "follow_camera",
    "edit_geometry", "edit_labels", "review_agent_proposal", "export_cad",
    "approve_geometry", "lock_geometry", "signoff_qa",
    "manage_members", "manage_training", "delete_resources", "manage_org",
  ],
};

export interface AccountUser {
  id: string;
  email: string;
  display_name: string;
  global_role: UserRole;
  avatar_color: string;
  avatar_url?: string | null;
  google_linked?: boolean;
  is_active: boolean;
  is_agent: boolean;
}

export interface CollabParticipant {
  session_id: string;
  user_id: string;
  name: string;
  role: UserRole;
  is_agent: boolean;
  color: string;
  cursor_xyz: Vec3 | null;
  camera_pos: Vec3 | null;
  camera_target: Vec3 | null;
  active_tool: string;
  active_feature_id: string | null;
  status_text: string;
  updated_at: number;
}

export interface AgentProposalItem {
  id: string;
  point_cloud_id: string;
  agent_user_id: string;
  target_geometry_id: string | null;
  proposal_type: string;
  feature_type: string;
  label: string;
  proposed_geometry: { vertices: Vec3[]; feature_type: string };
  confidence: number;
  rationale: string;
  status: "pending" | "accepted" | "adjusted" | "rejected";
  locked?: boolean;
  reviewed_by_user_id?: string | null;
  created_at?: string | null;
}

interface CollabState {
  // Auth / RBAC
  token: string | null;
  currentUser: AccountUser;
  authMode: "live" | "demo";
  authError: string | null;
  authBusy: boolean;
  googleClientId: string | null;
  teamMembers: AccountUser[];
  accountModalOpen: boolean;

  // SaaS workspace onboarding
  workspaceName: string;
  hasSignedUp: boolean;
  signupModalOpen: boolean;
  signupModalMode: "signup" | "login";
  welcomeBannerText: string | null;

  // Multiplayer presence
  connectedPointCloudId: string | null;
  wsConnected: boolean;
  presenceVisible: boolean;
  followingId: string | null;
  participants: CollabParticipant[];

  // Agentic CNN Co-Labeling
  proposals: AgentProposalItem[];
  activeProposalId: string | null;
  proposalTrayOpen: boolean;

  // Actions
  can: (perm: PermissionKey) => boolean;
  setAccountModalOpen: (open: boolean) => void;
  openSignupModal: (mode?: "signup" | "login") => void;
  closeSignupModal: () => void;
  dismissWelcomeBanner: () => void;
  completeWorkspaceSignup: (opts: {
    email: string;
    displayName: string;
    workspaceName?: string;
    role?: UserRole;
    password?: string;
    mode?: "signup" | "login";
  }) => Promise<boolean>;
  togglePresenceVisible: () => void;
  setFollowingId: (sessionId: string | null) => void;
  setProposalTrayOpen: (open: boolean) => void;
  setActiveProposalId: (id: string | null) => void;
  setDemoRole: (role: UserRole) => void;
  fetchAuthProviders: () => Promise<void>;
  signInWithGoogleCredential: (credential: string) => Promise<boolean>;
  login: (email: string, password: string) => Promise<boolean>;
  register: (email: string, password: string, displayName: string) => Promise<boolean>;
  logout: () => void;
  loadTeamMembers: () => Promise<void>;
  updateMemberRole: (userId: string, role: UserRole) => Promise<boolean>;
  connectRoom: (pointCloudId: string, geometries: GeometricAnnotationDTO[]) => void;
  disconnectRoom: () => void;
  publishLocalPresence: (patch: {
    cursor_xyz?: Vec3 | null;
    camera_pos?: Vec3 | null;
    camera_target?: Vec3 | null;
    active_tool?: string;
    status_text?: string;
  }) => void;
  resolveProposal: (id: string, decision: "accepted" | "adjusted" | "rejected", lock?: boolean) => Promise<void>;
}

const DEFAULT_DEMO_USER: AccountUser = {
  id: "local-workspace-user",
  email: "you@surv.ai",
  display_name: "Workspace Lead",
  global_role: "owner",
  avatar_color: "#EB5E28",
  is_active: true,
  is_agent: false,
};

const DEFAULT_TEAM: AccountUser[] = [
  DEFAULT_DEMO_USER,
  {
    id: "sim-drafter-01",
    email: "drafter@surv.ai",
    display_name: "CAD Drafter",
    global_role: "drafter",
    avatar_color: "#38bdf8",
    is_active: true,
    is_agent: false,
  },
  {
    id: "sim-pls-01",
    email: "pls@surv.ai",
    display_name: "PLS Reviewer",
    global_role: "pls_reviewer",
    avatar_color: "#10b981",
    is_active: true,
    is_agent: false,
  },
  {
    id: "gen9-paint-agent",
    email: "gen9-agent@surv.ai",
    display_name: "Gen-9 Agent",
    global_role: "agent",
    avatar_color: "#EB5E28",
    is_active: true,
    is_agent: true,
  },
];

let _ws: WebSocket | null = null;
let _simTimer: ReturnType<typeof setInterval> | null = null;
let _simTick = 0;
let _lastPubTs = 0;

function stopSim() {
  if (_simTimer) {
    clearInterval(_simTimer);
    _simTimer = null;
  }
}

function buildProposalsFromGeometries(pcId: string, geoms: GeometricAnnotationDTO[]): AgentProposalItem[] {
  const usable = geoms.filter((g) => (g.geometry?.vertices?.length ?? 0) >= 2);
  const pickVerts = (g: GeometricAnnotationDTO | undefined, fallback: Vec3[]): Vec3[] => {
    const raw = g?.geometry?.vertices;
    if (!raw || raw.length < 2) return fallback;
    return raw.map((v) => [Number(v[0]), Number(v[1]), Number(v[2]) + 0.04]);
  };

  const arrowG = usable.find((g) => g.geometry?.feature_type === "turn_arrow");
  const xwlkG = usable.find((g) => g.geometry?.feature_type === "crosswalk");
  const curbG = usable.find((g) => g.geometry?.feature_type === "top_of_curb" || g.geometry?.feature_type === "curb_flowline");

  const arrowFallback: Vec3[] = [
    [-2.4, -10.5, 0.08],
    [-2.1, -9.2, 0.08],
    [-1.4, -8.8, 0.08],
    [-1.5, -8.4, 0.08],
    [-0.6, -9.0, 0.08],
    [-1.5, -9.6, 0.08],
    [-1.4, -9.2, 0.08],
    [-2.0, -9.4, 0.08],
    [-2.0, -10.5, 0.08],
  ];
  const xwFallback: Vec3[] = [
    [-4.2, -7.8, 0.06],
    [-3.6, -7.5, 0.06],
    [-4.8, -5.0, 0.06],
    [-5.4, -5.3, 0.06],
  ];
  const curbFallback: Vec3[] = [
    [-7.5, -11.5, 0.14],
    [-8.6, -9.4, 0.12],
    [-10.1, -7.9, 0.08],
    [-11.8, -6.9, 0.12],
  ];

  const vArrow = pickVerts(arrowG, arrowFallback);
  const vXw = pickVerts(xwlkG, xwFallback);
  const vCurb = pickVerts(curbG, curbFallback);

  return [
    {
      id: `prop-arrow-${pcId}`,
      point_cloud_id: pcId,
      agent_user_id: "gen9-paint-agent",
      target_geometry_id: arrowG?.id || null,
      proposal_type: "template_snap",
      feature_type: "turn_arrow",
      label: "Right Turn Arrow",
      proposed_geometry: { vertices: vArrow, feature_type: "turn_arrow" },
      confidence: 0.93,
      rationale: "Snapped noisy pavement contour to canonical MUTCD Right Turn Arrow template (V-ROAD-MRKG-SYMB).",
      status: "pending",
    },
    {
      id: `prop-xwlk-${pcId}`,
      point_cloud_id: pcId,
      agent_user_id: "gen9-paint-agent",
      target_geometry_id: xwlkG?.id || null,
      proposal_type: "axis_regularize",
      feature_type: "crosswalk",
      label: "Crosswalk / Path of Travel",
      proposed_geometry: { vertices: vXw, feature_type: "crosswalk" },
      confidence: 0.89,
      rationale: "Aligned crosswalk bar edges to lane heading ±2° and regularized bar spacing (V-ROAD-MRKG-XWLK).",
      status: "pending",
    },
    {
      id: `prop-ramp-${pcId}`,
      point_cloud_id: pcId,
      agent_user_id: "gen9-paint-agent",
      target_geometry_id: curbG?.id || null,
      proposal_type: "curb_cut_split",
      feature_type: "curb_flowline",
      label: "ADA Curb Ramp Transition",
      proposed_geometry: { vertices: vCurb, feature_type: "curb_flowline" },
      confidence: 0.86,
      rationale: "Detected dropped curb step (< 0.05m HAG delta) — kept FL continuous across ramp flare (V-PVMT-RAMP-ADA).",
      status: "pending",
    },
  ];
}

function buildSamplePath(geoms: GeometricAnnotationDTO[]): Vec3[] {
  const pts: Vec3[] = [];
  for (const g of geoms) {
    const verts = g.geometry?.vertices;
    if (!verts || verts.length < 2) continue;
    for (let i = 0; i < verts.length - 1; i++) {
      const a = verts[i], b = verts[i + 1];
      for (let s = 0; s < 3; s++) {
        const t = s / 3;
        pts.push([
          a[0] + (b[0] - a[0]) * t,
          a[1] + (b[1] - a[1]) * t,
          a[2] + (b[2] - a[2]) * t,
        ]);
      }
      if (pts.length >= 160) return pts;
    }
  }
  if (pts.length === 0) {
    for (let i = 0; i < 64; i++) {
      const ang = (i / 64) * Math.PI * 2;
      pts.push([Math.cos(ang) * 8, Math.sin(ang) * 6, 0.12]);
    }
  }
  return pts;
}

function loadSavedAuth(): { token: string | null; user: AccountUser } {
  if (typeof window === "undefined") return { token: null, user: DEFAULT_DEMO_USER };
  try {
    const raw = window.localStorage.getItem("survai_auth_v1");
    if (!raw) return { token: null, user: DEFAULT_DEMO_USER };
    const parsed = JSON.parse(raw) as { token?: string; user?: AccountUser };
    if (parsed?.user?.global_role && parsed.user.global_role in ROLE_PERMISSIONS) {
      return { token: parsed.token || null, user: parsed.user };
    }
  } catch {
    // ignore storage errors
  }
  return { token: null, user: DEFAULT_DEMO_USER };
}

function persistAuth(token: string | null, user: AccountUser) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem("survai_auth_v1", JSON.stringify({ token, user }));
  } catch {
    // ignore
  }
}

function decodeJwtPayload(jwt: string): Record<string, unknown> | null {
  try {
    const parts = jwt.split(".");
    if (parts.length !== 3) return null;
    const b64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const pad = "=".repeat((4 - (b64.length % 4)) % 4);
    const json = atob(b64 + pad);
    return JSON.parse(json) as Record<string, unknown>;
  } catch {
    return null;
  }
}

const GENERIC_EMAIL_DOMAINS = new Set([
  "gmail.com",
  "googlemail.com",
  "outlook.com",
  "hotmail.com",
  "yahoo.com",
  "icloud.com",
  "proton.me",
  "protonmail.com",
  "me.com",
  "live.com",
  "aol.com",
]);

export function deriveWorkspaceName(email: string, displayName: string): string {
  const domain = email.split("@")[1]?.toLowerCase().trim() || "";
  if (domain && !GENERIC_EMAIL_DOMAINS.has(domain)) {
    const stem = domain.split(".")[0].replace(/[-_]+/g, " ").trim();
    if (stem.length >= 2) {
      const titled = stem
        .split(/\s+/)
        .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
        .join(" ");
      return `${titled} Workspace`;
    }
  }
  const first = displayName.trim().split(/\s+/)[0] || "Survey";
  return `${first}'s Workspace`;
}

function loadSavedWorkspace(): { workspaceName: string; hasSignedUp: boolean } {
  if (typeof window === "undefined") return { workspaceName: "Guest Sandbox", hasSignedUp: false };
  try {
    const raw = window.localStorage.getItem("survai_workspace_v1");
    if (!raw) return { workspaceName: "Guest Sandbox", hasSignedUp: false };
    const parsed = JSON.parse(raw) as { workspaceName?: string; hasSignedUp?: boolean };
    if (parsed?.workspaceName) {
      return { workspaceName: parsed.workspaceName, hasSignedUp: Boolean(parsed.hasSignedUp) };
    }
  } catch {
    // ignore storage errors
  }
  return { workspaceName: "Guest Sandbox", hasSignedUp: false };
}

function persistWorkspace(workspaceName: string, hasSignedUp: boolean) {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem("survai_workspace_v1", JSON.stringify({ workspaceName, hasSignedUp }));
  } catch {
    // ignore
  }
}

export const useCollabStore = create<CollabState>((set, get) => {
  const initial = loadSavedAuth();
  const initialWs = loadSavedWorkspace();
  return {
    token: initial.token,
    currentUser: initial.user,
    authMode: typeof window !== "undefined" && !shouldUseStaticDemoOnly() ? "live" : "demo",
    authError: null,
    authBusy: false,
    googleClientId: process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID || null,
    teamMembers: DEFAULT_TEAM,
    accountModalOpen: false,

    workspaceName: initialWs.workspaceName,
    hasSignedUp: initialWs.hasSignedUp,
    signupModalOpen: false,
    signupModalMode: "signup",
    welcomeBannerText: null,

    connectedPointCloudId: null,
    wsConnected: false,
    presenceVisible: true,
    followingId: null,
    participants: [],

    proposals: [],
    activeProposalId: null,
    proposalTrayOpen: false,

    can: (perm) => {
      const role = get().currentUser.global_role;
      return (ROLE_PERMISSIONS[role] || []).includes(perm);
    },

    setAccountModalOpen: (open) => {
      set({ accountModalOpen: open, authError: null });
      if (open) {
        void get().fetchAuthProviders();
        if (!shouldUseStaticDemoOnly() && get().token && get().can("manage_members")) {
          void get().loadTeamMembers();
        }
      }
    },

    openSignupModal: (mode = "signup") => {
      set({ signupModalOpen: true, signupModalMode: mode, authError: null });
      void get().fetchAuthProviders();
    },

    closeSignupModal: () => set({ signupModalOpen: false, authError: null }),

    dismissWelcomeBanner: () => set({ welcomeBannerText: null }),

    completeWorkspaceSignup: async ({ email, displayName, workspaceName, role = "owner", password, mode = "signup" }) => {
      const cleanEmail = email.trim().toLowerCase();
      const cleanName = (displayName.trim() || cleanEmail.split("@")[0] || "Survey Lead").slice(0, 64);
      if (!cleanEmail || !cleanEmail.includes("@")) {
        set({ authError: "Enter a valid work email address." });
        return false;
      }
      const nextWs = (workspaceName?.trim() || deriveWorkspaceName(cleanEmail, cleanName)).slice(0, 64);

      if (!shouldUseStaticDemoOnly() && password) {
        const ok =
          mode === "login"
            ? await get().login(cleanEmail, password)
            : await get().register(cleanEmail, password, cleanName);
        if (!ok) return false;
        persistWorkspace(nextWs, true);
        set({
          workspaceName: nextWs,
          hasSignedUp: true,
          signupModalOpen: false,
          welcomeBannerText: `${nextWs} ready · Signalized Intersection loaded`,
        });
        return true;
      }

      const safeRole: UserRole = role === "agent" ? "owner" : role;
      const user: AccountUser = {
        id: `ws-${cleanEmail.replace(/[^a-z0-9]/g, "-")}`,
        email: cleanEmail,
        display_name: cleanName,
        global_role: safeRole,
        avatar_color: ROLE_META[safeRole]?.color || "#EB5E28",
        is_active: true,
        is_agent: false,
      };
      persistAuth(null, user);
      persistWorkspace(nextWs, true);
      set((s) => ({
        currentUser: user,
        teamMembers: [user, ...s.teamMembers.filter((m) => m.id !== user.id && m.id !== "local-workspace-user")],
        workspaceName: nextWs,
        hasSignedUp: true,
        signupModalOpen: false,
        authBusy: false,
        authError: null,
        welcomeBannerText: `${nextWs} ready · Signalized Intersection loaded`,
      }));
      useLabelStore.getState().showHistoryToast(`${nextWs} ready`);
      return true;
    },

    togglePresenceVisible: () => set((s) => ({ presenceVisible: !s.presenceVisible })),

    setFollowingId: (sessionId) => set({ followingId: sessionId }),

    setProposalTrayOpen: (open) => set({ proposalTrayOpen: open }),

    setActiveProposalId: (id) => set({ activeProposalId: id }),

    setDemoRole: (role) => {
      const cur = get().currentUser;
      const updated: AccountUser = {
        ...cur,
        global_role: role,
        avatar_color: ROLE_META[role]?.color || cur.avatar_color,
      };
      persistAuth(get().token, updated);
      set((s) => ({
        currentUser: updated,
        teamMembers: s.teamMembers.map((m) => (m.id === updated.id ? updated : m)),
      }));
      useLabelStore.getState().showHistoryToast(`Active role: ${ROLE_META[role].label}`);
    },

    fetchAuthProviders: async () => {
      if (shouldUseStaticDemoOnly()) return;
      try {
        const res = await fetch(`${API_BASE}/api/auth/providers`);
        if (!res.ok) return;
        const data = (await res.json()) as { google_enabled?: boolean; google_client_id?: string | null };
        if (data.google_client_id && !get().googleClientId) {
          set({ googleClientId: data.google_client_id });
        }
      } catch {
        // ignore network errors
      }
    },

    signInWithGoogleCredential: async (credential) => {
      set({ authBusy: true, authError: null });
      if (shouldUseStaticDemoOnly()) {
        const claims = decodeJwtPayload(credential);
        if (!claims?.email || !claims?.sub) {
          set({ authBusy: false, authError: "Could not read Google account profile." });
          return false;
        }
        const role = get().currentUser.global_role;
        const user: AccountUser = {
          id: `google-${String(claims.sub)}`,
          email: String(claims.email),
          display_name: String(claims.name || String(claims.email).split("@")[0]),
          global_role: role,
          avatar_color: ROLE_META[role]?.color || "#EB5E28",
          avatar_url: typeof claims.picture === "string" ? claims.picture : null,
          google_linked: true,
          is_active: true,
          is_agent: false,
        };
        persistAuth(null, user);
        const curWs = get().workspaceName;
        const nextWs = curWs && curWs !== "Guest Sandbox" ? curWs : deriveWorkspaceName(user.email, user.display_name);
        persistWorkspace(nextWs, true);
        set((s) => ({
          currentUser: user,
          teamMembers: [user, ...s.teamMembers.filter((m) => m.id !== user.id && m.id !== "local-workspace-user")],
          workspaceName: nextWs,
          hasSignedUp: true,
          signupModalOpen: false,
          authBusy: false,
          authError: null,
          welcomeBannerText: `${nextWs} ready · Signalized Intersection loaded`,
        }));
        useLabelStore.getState().showHistoryToast(`Signed in with Google: ${user.display_name}`);
        return true;
      }
      try {
        const res = await fetch(`${API_BASE}/api/auth/google`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ credential }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data?.detail || "Google sign-in failed.");
        persistAuth(data.token, data.user);
        const curWs = get().workspaceName;
        const nextWs = curWs && curWs !== "Guest Sandbox" ? curWs : deriveWorkspaceName(data.user.email, data.user.display_name);
        persistWorkspace(nextWs, true);
        set({
          token: data.token,
          currentUser: data.user,
          authMode: "live",
          workspaceName: nextWs,
          hasSignedUp: true,
          signupModalOpen: false,
          authBusy: false,
          authError: null,
          welcomeBannerText: `${nextWs} ready · Signalized Intersection loaded`,
        });
        if ((ROLE_PERMISSIONS[data.user.global_role as UserRole] || []).includes("manage_members")) {
          void get().loadTeamMembers();
        }
        useLabelStore.getState().showHistoryToast(`Signed in with Google: ${data.user.display_name}`);
        return true;
      } catch (e) {
        set({ authBusy: false, authError: (e as Error).message });
        return false;
      }
    },

    login: async (email, password) => {
      if (shouldUseStaticDemoOnly()) {
        set({ authError: "Live login requires a connected backend. Use the role switcher below in static demo mode." });
        return false;
      }
      set({ authBusy: true, authError: null });
      try {
        const res = await fetch(`${API_BASE}/api/auth/login`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data?.detail || "Sign-in failed.");
        persistAuth(data.token, data.user);
        const curWs = get().workspaceName;
        const nextWs = curWs && curWs !== "Guest Sandbox" ? curWs : deriveWorkspaceName(data.user.email, data.user.display_name);
        persistWorkspace(nextWs, true);
        set({
          token: data.token,
          currentUser: data.user,
          authMode: "live",
          workspaceName: nextWs,
          hasSignedUp: true,
          signupModalOpen: false,
          authBusy: false,
          authError: null,
          welcomeBannerText: `${nextWs} ready · Signalized Intersection loaded`,
        });
        if ((ROLE_PERMISSIONS[data.user.global_role as UserRole] || []).includes("manage_members")) {
          void get().loadTeamMembers();
        }
        return true;
      } catch (e) {
        set({ authBusy: false, authError: (e as Error).message });
        return false;
      }
    },

    register: async (email, password, displayName) => {
      if (shouldUseStaticDemoOnly()) {
        set({ authError: "Account creation requires a connected backend. Use the role switcher below in static demo mode." });
        return false;
      }
      set({ authBusy: true, authError: null });
      try {
        const res = await fetch(`${API_BASE}/api/auth/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password, display_name: displayName }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data?.detail || "Registration failed.");
        persistAuth(data.token, data.user);
        const curWs = get().workspaceName;
        const nextWs = curWs && curWs !== "Guest Sandbox" ? curWs : deriveWorkspaceName(data.user.email, data.user.display_name);
        persistWorkspace(nextWs, true);
        set({
          token: data.token,
          currentUser: data.user,
          authMode: "live",
          workspaceName: nextWs,
          hasSignedUp: true,
          signupModalOpen: false,
          authBusy: false,
          authError: null,
          welcomeBannerText: `${nextWs} ready · Signalized Intersection loaded`,
        });
        return true;
      } catch (e) {
        set({ authBusy: false, authError: (e as Error).message });
        return false;
      }
    },

    logout: () => {
      if (typeof window !== "undefined") {
        window.localStorage.removeItem("survai_auth_v1");
        window.localStorage.removeItem("survai_workspace_v1");
      }
      set({
        token: null,
        currentUser: DEFAULT_DEMO_USER,
        workspaceName: "Guest Sandbox",
        hasSignedUp: false,
        welcomeBannerText: null,
        authError: null,
      });
    },

    loadTeamMembers: async () => {
      const tok = get().token;
      if (shouldUseStaticDemoOnly() || !tok) return;
      try {
        const res = await fetch(`${API_BASE}/api/auth/users`, {
          headers: { Authorization: `Bearer ${tok}` },
        });
        if (!res.ok) return;
        const users = (await res.json()) as AccountUser[];
        if (Array.isArray(users) && users.length > 0) set({ teamMembers: users });
      } catch {
        // ignore network errors
      }
    },

    updateMemberRole: async (userId, role) => {
      if (!get().can("manage_members")) {
        set({ authError: "Only Owner or Admin can modify team roles." });
        return false;
      }
      if (shouldUseStaticDemoOnly() || !get().token) {
        set((s) => {
          const nextMembers = s.teamMembers.map((m) =>
            m.id === userId ? { ...m, global_role: role, avatar_color: ROLE_META[role].color } : m
          );
          const nextCur = s.currentUser.id === userId ? nextMembers.find((m) => m.id === userId) || s.currentUser : s.currentUser;
          return { teamMembers: nextMembers, currentUser: nextCur };
        });
        useLabelStore.getState().showHistoryToast(`Updated role to ${ROLE_META[role].label}`);
        return true;
      }
      try {
        const res = await fetch(`${API_BASE}/api/auth/users/${userId}/role`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json", Authorization: `Bearer ${get().token}` },
          body: JSON.stringify({ role }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data?.detail || "Failed to update role.");
        set((s) => ({
          teamMembers: s.teamMembers.map((m) => (m.id === userId ? data.user : m)),
          currentUser: s.currentUser.id === userId ? data.user : s.currentUser,
        }));
        return true;
      } catch (e) {
        set({ authError: (e as Error).message });
        return false;
      }
    },

    disconnectRoom: () => {
      stopSim();
      if (_ws) {
        try { _ws.close(); } catch { /* ignore */ }
        _ws = null;
      }
      set({ connectedPointCloudId: null, wsConnected: false, followingId: null, participants: [] });
    },

    connectRoom: (pointCloudId, geometries) => {
      if (get().connectedPointCloudId === pointCloudId && (_ws || _simTimer)) return;
      get().disconnectRoom();

      const seededProposals = buildProposalsFromGeometries(pointCloudId, geometries);
      set({
        connectedPointCloudId: pointCloudId,
        proposals: seededProposals,
        activeProposalId: seededProposals[0]?.id || null,
      });

      const startPresenceSim = () => {
        stopSim();
        const path = buildSamplePath(geometries);
        const updateSim = () => {
          _simTick += 1;
          const idxDrafter = (_simTick * 2) % path.length;
          const idxAgent = (_simTick * 3 + Math.floor(path.length / 2)) % path.length;
          const pD = path[idxDrafter];
          const pA = path[idxAgent];
          const now = Date.now() / 1000;
          const drafter: CollabParticipant = {
            session_id: "sim-drafter-session",
            user_id: "sim-drafter-01",
            name: "CAD Drafter",
            role: "drafter",
            is_agent: false,
            color: "#38bdf8",
            cursor_xyz: pD,
            camera_pos: [pD[0] + 10.5, pD[1] - 11.5, pD[2] + 8.5],
            camera_target: [pD[0], pD[1], pD[2]],
            active_tool: "polyline",
            active_feature_id: null,
            status_text: "Checking curb breaklines",
            updated_at: now,
          };
          const agent: CollabParticipant = {
            session_id: "sim-gen9-agent",
            user_id: "gen9-paint-agent",
            name: "Gen-9 Agent",
            role: "agent",
            is_agent: true,
            color: "#EB5E28",
            cursor_xyz: pA,
            camera_pos: [pA[0] - 8.5, pA[1] - 9.5, pA[2] + 9.0],
            camera_target: [pA[0], pA[1], pA[2]],
            active_tool: "agent_cnn",
            active_feature_id: seededProposals[0]?.id || null,
            status_text: "Refining paint & curb cuts",
            updated_at: now,
          };
          set({ participants: [drafter, agent] });
        };
        updateSim();
        _simTimer = setInterval(updateSim, 1800);
      };

      if (shouldUseStaticDemoOnly()) {
        startPresenceSim();
        return;
      }

      // Live WebSocket connection with clean fallback to local simulation if backend WS isn't reachable
      const tok = get().token;
      const u = get().currentUser;
      const qs = new URLSearchParams({
        name: u.display_name,
        user_id: u.id,
        color: u.avatar_color,
      });
      if (tok) qs.set("token", tok);
      try {
        const ws = new WebSocket(`${WS_BASE}/ws/presence/${encodeURIComponent(pointCloudId)}?${qs.toString()}`);
        _ws = ws;
        ws.onopen = () => {
          set({ wsConnected: true });
        };
        ws.onmessage = (ev) => {
          try {
            const msg = JSON.parse(String(ev.data));
            if (msg.type === "room_state") {
              const remotes = (msg.participants || []).filter((p: CollabParticipant) => p.session_id !== msg.session_id);
              if (remotes.length > 0) set({ participants: remotes });
              else startPresenceSim();
              if (Array.isArray(msg.proposals) && msg.proposals.length > 0) {
                set({ proposals: msg.proposals, activeProposalId: msg.proposals[0]?.id || null });
              }
            } else if (msg.type === "participant_joined" && msg.participant) {
              stopSim();
              set((s) => ({
                participants: [...s.participants.filter((p) => p.session_id !== msg.participant.session_id), msg.participant],
              }));
            } else if (msg.type === "presence_update" && msg.participant) {
              set((s) => {
                const exists = s.participants.some((p) => p.session_id === msg.participant.session_id);
                return {
                  participants: exists
                    ? s.participants.map((p) => (p.session_id === msg.participant.session_id ? msg.participant : p))
                    : [...s.participants, msg.participant],
                };
              });
            } else if (msg.type === "participant_left" && msg.session_id) {
              set((s) => ({
                participants: s.participants.filter((p) => p.session_id !== msg.session_id),
                followingId: s.followingId === msg.session_id ? null : s.followingId,
              }));
            } else if (msg.type === "agent_proposal" && msg.proposal) {
              set((s) => ({ proposals: [msg.proposal, ...s.proposals] }));
            } else if (msg.type === "proposal_resolved" && msg.proposal) {
              set((s) => ({
                proposals: s.proposals.map((p) => (p.id === msg.proposal.id ? msg.proposal : p)),
              }));
            }
          } catch {
            // ignore malformed WS frames
          }
        };
        ws.onerror = () => {
          set({ wsConnected: false });
          if (get().participants.length === 0) startPresenceSim();
        };
        ws.onclose = () => {
          if (_ws === ws) _ws = null;
          set({ wsConnected: false });
        };
      } catch {
        startPresenceSim();
      }
    },

    publishLocalPresence: (patch) => {
      const now = performance.now();
      if (now - _lastPubTs < 125) return;
      _lastPubTs = now;
      if (_ws && _ws.readyState === WebSocket.OPEN) {
        try {
          _ws.send(JSON.stringify({ type: "presence_update", ...patch }));
        } catch {
          // ignore send failure
        }
      }
    },

    resolveProposal: async (id, decision, lock = false) => {
      const state = get();
      if (!state.can("review_agent_proposal")) {
        useLabelStore.getState().showHistoryToast("Read-only role: cannot resolve CNN proposals");
        return;
      }
      if (lock && !state.can("approve_geometry")) {
        useLabelStore.getState().showHistoryToast("PLS Reviewer or higher required to lock geometry");
        return;
      }
      const prop = state.proposals.find((p) => p.id === id);
      if (!prop) return;

      // Live backend persistence when connected with a real DB proposal ID + session token
      if (!shouldUseStaticDemoOnly() && state.token && !id.startsWith("prop-")) {
        try {
          const res = await fetch(`${API_BASE}/api/collab/agent-proposals/${id}/resolve`, {
            method: "POST",
            headers: { "Content-Type": "application/json", Authorization: `Bearer ${state.token}` },
            body: JSON.stringify({ decision, lock }),
          });
          if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            useLabelStore.getState().showHistoryToast(err?.detail || "Failed to resolve proposal");
            return;
          }
        } catch {
          // continue with local state update fallback
        }
      }

      // Commit accepted/adjusted geometry directly into Studio CAD overlay
      if (decision === "accepted" || decision === "adjusted") {
        const ls = useLabelStore.getState();
        const geomDto: GeometricAnnotationDTO = {
          id: `ai-prop-${prop.id}`,
          point_cloud_id: prop.point_cloud_id,
          annotator_id: state.currentUser.id,
          annotation_type: prop.feature_type === "crosswalk" || prop.feature_type === "turn_arrow" ? "polygon" : "polyline",
          class_id: prop.feature_type === "turn_arrow" || prop.feature_type === "crosswalk" ? 2 : 3,
          instance_id: Date.now() % 10000,
          label: prop.label,
          geometry: prop.proposed_geometry,
          attributes: {
            source_agent: "Gen-9 Agent",
            confidence: prop.confidence,
            locked: lock,
            rationale: prop.rationale,
          },
          confidence: prop.confidence,
          source: "ai",
          review_status: lock ? "approved" : decision === "adjusted" ? "corrected" : "approved",
          edit_count: decision === "adjusted" ? 1 : 0,
          created_at: new Date().toISOString(),
        };
        if (!ls.geometries.some((g) => g.id === geomDto.id)) {
          ls.recordCreatedGeometry(geomDto);
        }
        ls.showHistoryToast(
          lock ? `Approved & locked: ${prop.label}` : decision === "adjusted" ? `Loaded for CAD edit: ${prop.label}` : `Accepted CNN adjustment: ${prop.label}`
        );
      } else {
        useLabelStore.getState().showHistoryToast(`Rejected proposal: ${prop.label}`);
      }

      set((s) => {
        const next = s.proposals.map((p) => (p.id === id ? { ...p, status: decision, locked: lock } : p));
        const nextPending = next.find((p) => p.status === "pending");
        return { proposals: next, activeProposalId: nextPending?.id || null };
      });
    },
  };
});
