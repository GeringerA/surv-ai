"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Lock } from "lucide-react";

import { SurvLogoMark } from "@/components/brand/SurvLogoMark";
import { shouldUseStaticDemoOnly } from "@/lib/api";

export function PrivateWorkspaceGate({
  title = "Private Workspace",
  children,
}: {
  title?: string;
  children: React.ReactNode;
}) {
  const [locked, setLocked] = useState(true);

  useEffect(() => {
    setLocked(shouldUseStaticDemoOnly());
  }, []);

  if (locked) {
    return (
      <div className="flex h-full items-center justify-center bg-[#FAF8F4] p-6 text-[#141210]">
        <div className="max-w-md rounded-2xl border-[1.5px] border-[#141210] bg-white p-6 text-center shadow-[0_16px_40px_rgba(20,18,16,0.08)]">
          <div className="mx-auto mb-3 flex items-center justify-center gap-2">
            <SurvLogoMark className="h-6 w-auto text-[#141210]" strokeWidth={10.5} />
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-[#EB5E28]/35 bg-[#FDEAE2] text-[#EB5E28]">
              <Lock className="h-4 w-4" />
            </div>
          </div>
          <h1 className="font-mono text-sm font-bold tracking-wide text-[#141210] uppercase">
            {title}
          </h1>
          <p className="mt-2 text-xs leading-relaxed text-[#6D665E]">
            This workspace requires an authenticated local ML server connection and is disabled on the public static showcase.
          </p>
          <Link
            href="/studio"
            className="mt-5 inline-flex items-center gap-1.5 rounded-xl bg-[#141210] px-4 py-2 font-mono text-xs font-semibold text-[#FAF8F4] transition-colors hover:bg-[#EB5E28]"
          >
            Open 3D Studio <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>
    );
  }

  return <>{children}</>;
}
