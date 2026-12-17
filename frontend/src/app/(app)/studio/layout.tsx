import type { Metadata } from "next";
import React from "react";

export const metadata: Metadata = {
  title: "surv.ai Studio — Interactive 3D LiDAR to CAD",
  description:
    "Inspect 3D LiDAR point clouds, cut true-scale cross sections, snap CAD vertices and export Civil 3D DXF & GeoJSON in the browser.",
  openGraph: {
    type: "website",
    url: "https://surv.ai/studio",
    siteName: "surv.ai",
    title: "surv.ai Studio — Interactive 3D LiDAR to CAD",
    description:
      "Inspect 3D LiDAR point clouds, cut true-scale cross sections, snap CAD vertices and export Civil 3D DXF & GeoJSON in the browser.",
    images: [
      {
        url: "https://surv.ai/og-card.jpg",
        width: 1200,
        height: 630,
        alt: "surv.ai interactive 3D LiDAR point cloud with extracted Civil 3D CAD linework",
        type: "image/jpeg",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "surv.ai Studio — Interactive 3D LiDAR to CAD",
    description:
      "Inspect 3D LiDAR point clouds, cut true-scale cross sections and export layered Civil 3D DXF & GeoJSON.",
    images: [
      {
        url: "https://surv.ai/og-card.jpg",
        alt: "surv.ai interactive 3D LiDAR point cloud with extracted Civil 3D CAD linework",
      },
    ],
  },
};

export default function StudioLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return children;
}
