"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Box,
  BrainCircuit,
  Cpu,
  Database,
  Home,
  Layers,
} from "lucide-react";

import { api, HealthInfo } from "@/lib/api";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/studio", label: "3D Studio", icon: Box },
  { href: "/datasets", label: "Datasets", icon: Database },
  { href: "/training", label: "Training Lab", icon: BrainCircuit },
  { href: "/models", label: "Model Registry", icon: Layers },
];

export function AppSidebar() {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthInfo | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  return (
    <aside className="flex h-full w-14 shrink-0 flex-col items-center justify-between border-r border-[#222225] bg-[#0a0a0a] py-2.5">
      <div className="flex w-full flex-col items-center gap-3">
        <Link
          href="/"
          title="SURV.AI Home"
          className="flex h-9 w-9 items-center justify-center rounded-sm border border-[#323238] bg-[#111113] font-mono text-[11px] font-bold tracking-tighter text-zinc-100 hover:border-amber-600/70 hover:text-amber-500"
        >
          S.AI
        </Link>

        <nav className="flex w-full flex-col items-center gap-1 px-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href || pathname.startsWith(`${item.href}/`);
            return (
              <Link
                key={item.href}
                href={item.href}
                title={item.label}
                className={cn(
                  "relative flex h-9 w-full items-center justify-center rounded-sm border transition-colors",
                  active
                    ? "border-[#2e2e33] bg-[#18181b] text-amber-500"
                    : "border-transparent text-zinc-500 hover:bg-[#141416] hover:text-zinc-200"
                )}
              >
                {active && (
                  <span className="absolute top-1 bottom-1 left-0 w-0.5 bg-amber-600" />
                )}
                <Icon className="h-4 w-4" />
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="flex flex-col items-center gap-2">
        <div
          title={
            health
              ? `PyTorch ${health.pytorch_version} (${health.gpu_name || "CPU"})`
              : "Connecting to ML Server..."
          }
          className={cn(
            "flex h-8 w-8 items-center justify-center rounded-sm border border-[#222225] bg-[#111113]",
            health?.cuda_available
              ? "text-emerald-400"
              : health
              ? "text-amber-500"
              : "text-rose-400"
          )}
        >
          <Cpu className="h-3.5 w-3.5" />
        </div>

        <Link
          href="/"
          title="Workspace Home"
          className="flex h-8 w-8 items-center justify-center rounded-sm text-zinc-500 hover:bg-[#141416] hover:text-zinc-200"
        >
          <Home className="h-3.5 w-3.5" />
        </Link>
      </div>
    </aside>
  );
}
