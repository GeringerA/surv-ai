import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
});

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 1,
  themeColor: "#FAF8F4",
};

const SITE_DESCRIPTION =
  "surv.ai turns mobile, terrestrial and drone LiDAR into survey-grade 3D CAD — digital terrain models, property monuments, industrial objects, utilities and site linework — checked in section and exported to Civil 3D.";

const SOCIAL_IMAGE = {
  url: "https://surv.ai/og-card.jpg",
  width: 1200,
  height: 630,
  alt: "surv.ai interactive 3D LiDAR point cloud with extracted Civil 3D CAD linework",
  type: "image/jpeg",
};

export const metadata: Metadata = {
  metadataBase: new URL("https://surv.ai"),
  title: "surv.ai — LiDAR to Civil 3D linework & surfaces",
  description: SITE_DESCRIPTION,
  alternates: {
    canonical: "https://surv.ai",
  },
  openGraph: {
    type: "website",
    url: "https://surv.ai",
    siteName: "surv.ai",
    locale: "en_US",
    title: "surv.ai — Point clouds in. Civil 3D linework out.",
    description: SITE_DESCRIPTION,
    images: [SOCIAL_IMAGE],
  },
  twitter: {
    card: "summary_large_image",
    title: "surv.ai — Point clouds in. Civil 3D linework out.",
    description:
      "Turn mobile, terrestrial and drone LiDAR into survey-grade DTMs, property monuments, industrial objects, utilities and Civil 3D linework.",
    images: [
      {
        url: "https://surv.ai/og-card.jpg",
        alt: SOCIAL_IMAGE.alt,
      },
    ],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrainsMono.variable} h-full antialiased`}
    >
      <body className="min-h-full overflow-x-hidden bg-[#FAF8F4] text-[#141210]">
        {children}
      </body>
    </html>
  );
}
