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

export const metadata: Metadata = {
  title: "surv.ai — LiDAR to Civil 3D linework & surfaces",
  description:
    "surv.ai turns mobile, terrestrial and drone LiDAR into survey-grade 3D CAD — digital terrain models, property monuments, industrial objects, utilities and site linework — checked in section and exported to Civil 3D.",
  openGraph: {
    title: "surv.ai — Point clouds in. Civil 3D linework out.",
    description:
      "surv.ai turns mobile, terrestrial and drone LiDAR into survey-grade 3D CAD — digital terrain models, property monuments, industrial objects, utilities and site linework — checked in section and exported to Civil 3D.",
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
