import React from "react";
import { AppSidebar } from "@/components/viewer/AppSidebar";

export default function AppWorkspaceLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <div className="flex h-[100dvh] w-full overflow-hidden bg-[#0B0E13] text-zinc-100">
      <AppSidebar />
      <main className="relative min-w-0 flex-1 overflow-hidden">{children}</main>
    </div>
  );
}
