import type { Metadata } from "next";
import React from "react";

export const metadata: Metadata = {
  title: "surv.ai Studio",
};

export default function StudioLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
