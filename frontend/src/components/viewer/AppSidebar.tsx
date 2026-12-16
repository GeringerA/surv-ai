"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Box, BrainCircuit, Cpu, Database, Home, Info, Layers } from "lucide-react";

import { SurvLogoMark } from "@/components/brand/SurvLogoMark";
import { api, HealthInfo, shouldUseStaticDemoOnly } from "@/lib/api";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { href: "/studio", label: "3D Studio", Icon: Box },
  { href: "/datasets", label: "Datasets", Icon: Database },
  { href: "/training", label: "Training Lab", Icon: BrainCircuit },
  { href: "/models", label: "Model Registry", Icon: Layers },
  { href: "/info", label: "System Info & Version", Icon: Info },
];

export function AppSidebar() {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [staticOnly, setStaticOnly] = useState(true);

  useEffect(() => {
    const s = shouldUseStaticDemoOnly();
    setStaticOnly(s);
    if (!s) {
      api.health().then(setHealth).catch(() => setHealth(null));
    }
  }, []);

  const visibleNavItems = staticOnly ? NAV_ITEMS.filter((item) => item.href === "/studio") : NAV_ITEMS;

  return (
    <aside className="hidden h-full w-14 shrink-0 flex-col items-center justify-between border-r border-[#222225] bg-[#0a0a0a] py-2.5 md:flex">
      <div className="flex w-full flex-col items-center gap-3">
        <Link href="/" title="surv.ai Home" className="flex h-9 w-9 items-center justify-center rounded-sm border border-[#323238] bg-[#111113] text-[#FAF8F4] hover:border-[#EB5E28] hover:text-[#EB5E28]">
          <SurvLogoMark className="h-5 w-auto" strokeWidth={11} />
        </Link>
        <nav className="flex w-full flex-col items-center gap-1 px-1.5">
          {visibleNavItems.map(({ href, label, Icon }) => {
            const active = pathname === href || pathname.startsWith(`${href}/`);
            return (
              <Link
                key={href}
                href={href}
                title={label}
                className={cn(
                  "relative flex h-9 w-full items-center justify-center rounded-sm border transition-colors",
                  active ? "border-[#2e2e33] bg-[#18181b] text-[#EB5E28]" : "border-transparent text-zinc-500 hover:bg-[#141416] hover:text-zinc-200"
                )}
              >
                {active && <span className="absolute top-1 bottom-1 left-0 w-0.5 bg-[#EB5E28]" />}
                <Icon className="h-4 w-4" />
              </Link>
            );
          })}
        </nav>
      </div>

      <div className="flex flex-col items-center gap-2">
        {!staticOnly && (
          <>
            <div
              title={health ? `PyTorch ${health.pytorch_version} (${health.gpu_name || "CPU"})` : "Connecting to ML Server..."}
              className={cn(
                "flex h-8 w-8 items-center justify-center rounded-sm border border-[#222225] bg-[#111113]",
                health?.cuda_available ? "text-emerald-400" : health ? "text-amber-500" : "text-rose-400"
              )}
            >
              <Cpu className="h-3.5 w-3.5" />
            </div>
            <Link
              href="/info"
              title={health ? `SURV.AI v${health.app_version || "1.3.0"} (${health.git_commit || "local"}) • Click for System Info` : "System Info & Version"}
              className="rounded-sm border border-[#222225] bg-[#111113] px-1 py-0.5 font-mono text-[9px] text-zinc-400 hover:border-amber-600/60 hover:text-amber-400"
            >
              v{health?.app_version || "1.3.0"}
            </Link>
          </>
        )}
        <Link href="/" title="Workspace Home" className="flex h-8 w-8 items-center justify-center rounded-sm text-zinc-500 hover:bg-[#141416] hover:text-zinc-200">
          <Home className="h-3.5 w-3.5" />
        </Link>
      </div>
    </aside>
  );
}
