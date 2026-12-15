"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Lock } from "lucide-react";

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
      <div className="flex h-full items-center justify-center bg-black p-6">
        <div className="max-w-md rounded-sm border border-[#222225] bg-[#0a0a0a] p-6 text-center">
          <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-sm border border-amber-600/40 bg-amber-600/10 text-amber-400">
            <Lock className="h-4 w-4" />
          </div>
          <h1 className="font-mono text-sm font-bold tracking-wide text-zinc-100 uppercase">
            {title}
          </h1>
          <p className="mt-2 text-xs leading-relaxed text-zinc-400">
            This workspace requires an authenticated local ML server connection and is disabled on the public static showcase.
          </p>
          <Link
            href="/studio"
            className="mt-5 inline-flex items-center gap-1.5 rounded-sm bg-amber-600 px-4 py-2 font-mono text-xs font-semibold text-black hover:bg-amber-500"
          >
            Open 3D Studio <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </div>
    );
  }

  return <>{children}</>;
}
