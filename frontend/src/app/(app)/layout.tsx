import React from "react";
import { AppSidebar } from "@/components/viewer/AppSidebar";

export default function AppWorkspaceLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <div className="flex h-screen w-screen overflow-hidden bg-black text-zinc-100">
      <AppSidebar />
      <main className="relative flex-1 overflow-hidden">{children}</main>
    </div>
  );
}
