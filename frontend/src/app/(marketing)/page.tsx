import React from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Download, ExternalLink, Layers, Ruler, Sliders, Upload, Zap } from "lucide-react";

import { InteractiveHero3D } from "@/components/marketing/InteractiveHero3D";

const WANDB_REPORT_URL =
  "https://forge.coreweave.com/wandb/geringeradam/surv-ai/reports/SurvAI-From-Raw-Mobile-LiDAR-to-Survey-Grade-3D-Curbs-ALTA-NSPS-Linework-Gen-8-Status---VmlldzoxODQyNDE1Ng?accessToken=gsvnj2orbaqr2r2ia90vwhlrydf1ygy84vao3ez816sa3ovbstrnofo3584nqzp9";

const VALUE_CARDS = [
  {
    value: "10× Faster",
    label: "LiDAR-to-CAD Turnaround",
    detail: "Turn dense mobile, terrestrial, or UAV scans into complete roadway & utility linework in minutes.",
    accent: "text-emerald-400",
  },
  {
    value: "Full Asset Suite",
    label: "Curbs, Paint, Lights & Utilities",
    detail: "Automated 3D vectorization for curbs, striping, crosswalks, streetlights, signals, signs, hydrants & manholes.",
    accent: "text-cyan-400",
  },
  {
    value: "Civil 3D Ready",
    label: "NCS Layered DXF & GeoJSON",
    detail: "Direct R2018 DXF exports with CAD survey blocks and $INSUNITS in International Foot, US Survey Foot, or Metric.",
    accent: "text-amber-400",
  },
  {
    value: "1:1 Section QA",
    label: "Interactive Surveyor Sign-Off",
    detail: "Inspect curbs in 1:1 transverse cuts, verify vertical clearances, and refine 3D nodes before delivery.",
    accent: "text-fuchsia-400",
  },
] as const;

const WORKFLOW_STAGES = [
  {
    step: "01",
    title: "Upload Any Scan",
    subtitle: "Sensor Agnostic",
    body: "Load full-height mobile SLAM, terrestrial, or aerial .LAS/.LAZ scans in International Foot (ft), US Survey Foot (sft), or Metric (m).",
    Icon: Upload,
  },
  {
    step: "02",
    title: "Extract Roadway & Utilities",
    subtitle: "Automated Multi-Layer Drafting",
    body: "Simultaneously extract 4-line curbs, white/yellow striping, crosswalks, streetlights, lampposts, traffic signals, signs, hydrants, and manholes.",
    Icon: Zap,
  },
  {
    step: "03",
    title: "Verify in 1:1 & Export",
    subtitle: "Surveyor-Grade Output",
    body: "Review elevations side-by-side in 1:1 cross-section, refine any vector in 3D, and export Civil 3D DXF blocks & breaklines in one click.",
    Icon: Ruler,
  },
] as const;

const NCS_LAYERS = [
  { layer: "V-ROAD-CURB-*", desc: "EOP, Flowline, TOC & BOC", hex: "#10b981" },
  { layer: "V-ROAD-MRKG-WHT/YLW", desc: "Lane Striping & Centerlines", hex: "#facc15" },
  { layer: "V-ROAD-MRKG-XWLK", desc: "Crosswalks, Stop Bars & Arrows", hex: "#f8fafc" },
  { layer: "V-LITE-POLE / V-ROAD-SGNL", desc: "Streetlights, Lampposts & Signals", hex: "#fbbf24" },
  { layer: "V-ROAD-SIGN / V-UTIL-POLE", desc: "Traffic Signs & Utility Poles", hex: "#22d3ee" },
  { layer: "V-UTIL-HYDR / V-UTIL-MHOL", desc: "Hydrants, Inlets & Manholes", hex: "#ef4444" },
] as const;

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[#06080c] text-zinc-100 selection:bg-emerald-500/30 selection:text-emerald-200">
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 bg-[linear-gradient(to_right,rgba(255,255,255,0.02)_1px,transparent_1px),linear-gradient(to_bottom,rgba(255,255,255,0.02)_1px,transparent_1px)] bg-[size:72px_72px]"
      />

      {/* Sticky Navigation */}
      <header className="sticky top-0 z-50 border-b border-white/[0.07] bg-[#06080c]/90 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-md border border-emerald-400/40 bg-emerald-500/15 font-mono text-xs font-bold text-emerald-300">
              S
            </span>
            <span className="text-sm font-bold tracking-tight text-white">surv.ai</span>
            <span className="hidden rounded border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[10px] text-zinc-400 sm:inline-block">
              3D FEATURE EXTRACTION
            </span>
          </Link>

          <nav className="hidden items-center gap-7 text-xs font-medium text-zinc-400 md:flex">
            <a href="#interactive-3d" className="transition-colors hover:text-white">Interactive 3D</a>
            <a href="#capabilities" className="transition-colors hover:text-white">Capabilities</a>
            <a href="#workflow" className="transition-colors hover:text-white">Workflow</a>
            <a href="#deliverables" className="transition-colors hover:text-white">Deliverables</a>
          </nav>

          <div className="flex items-center gap-2.5">
            <a
              href="/demo/alta_survey_complete.dxf"
              download
              className="hidden items-center gap-1.5 rounded-md border border-white/10 bg-white/[0.04] px-3 py-1.5 font-mono text-[11px] text-zinc-300 transition-colors hover:border-white/25 hover:text-white sm:inline-flex"
            >
              <Download className="h-3.5 w-3.5" /> Sample DXF
            </a>
            <Link
              href="/studio"
              className="inline-flex items-center gap-1.5 rounded-md bg-emerald-400 px-3.5 py-1.5 text-xs font-semibold text-black transition-colors hover:bg-emerald-300"
            >
              Launch Studio <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </header>

      <main className="relative z-10">
        {/* Hero Section */}
        <section id="interactive-3d" className="mx-auto max-w-7xl px-4 pt-10 pb-14 sm:px-6 lg:pt-14">
          <div className="mb-8 grid gap-8 lg:grid-cols-12 lg:items-end">
            <div className="lg:col-span-7">
              <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-emerald-400/30 bg-emerald-400/10 px-3 py-1 font-mono text-[11px] text-emerald-300">
                <span>Automated Mobile LiDAR to CAD · ft → sft → m</span>
              </div>
              <h1 className="text-3xl font-bold tracking-tight text-white sm:text-5xl lg:leading-[1.08]">
                Production 3D CAD From Mobile LiDAR. 10× Faster.
              </h1>
              <p className="mt-4 max-w-2xl text-sm leading-relaxed text-zinc-400 sm:text-base">
                Automatically extract 3D curbs, lane paint striping, crosswalks, streetlights, lampposts, traffic signals, signs, hydrants, and manholes ready for Civil 3D — native in International Foot, US Survey Foot, or Metric.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3 lg:col-span-5 lg:justify-end">
              <Link
                href="/studio"
                className="inline-flex items-center gap-2 rounded-lg bg-white px-5 py-2.5 text-sm font-semibold text-black shadow-lg transition-colors hover:bg-emerald-300"
              >
                Launch 3D Studio <ArrowRight className="h-4 w-4" />
              </Link>
              <a
                href="/demo/alta_survey_complete.dxf"
                download
                className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-[#0c1018] px-4 py-2.5 font-mono text-xs font-medium text-zinc-200 transition-colors hover:border-white/30 hover:bg-[#131823]"
              >
                <Download className="h-4 w-4 text-emerald-400" /> Sample DXF
              </a>
            </div>
          </div>

          <InteractiveHero3D />
        </section>

        {/* Customer Value Strip */}
        <section id="capabilities" className="border-y border-white/[0.07] bg-[#080b11]">
          <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {VALUE_CARDS.map((card) => (
                <div key={card.label} className="rounded-xl border border-white/[0.08] bg-[#0b0f17] p-5">
                  <div className={`font-mono text-3xl font-bold tracking-tight ${card.accent}`}>{card.value}</div>
                  <div className="mt-1.5 text-sm font-semibold text-white">{card.label}</div>
                  <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{card.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Production Workflow */}
        <section id="workflow" className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
          <div className="mb-10 max-w-2xl">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-cyan-400">Built For Production Teams</div>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
              From raw point clouds to field-verified Civil 3D linework.
            </h2>
          </div>

          <div className="grid gap-6 lg:grid-cols-3">
            {WORKFLOW_STAGES.map(({ step, title, subtitle, body, Icon }) => (
              <div key={step} className="rounded-xl border border-white/[0.08] bg-[#0a0d14] p-6">
                <div className="mb-4 flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-zinc-500">{step}</span>
                  <span className="flex h-9 w-9 items-center justify-center rounded-lg border border-white/10 bg-white/[0.04]">
                    <Icon className="h-4 w-4 text-emerald-300" />
                  </span>
                </div>
                <div className="font-mono text-[11px] uppercase tracking-wider text-emerald-400">{subtitle}</div>
                <h3 className="mt-1 text-lg font-semibold text-white">{title}</h3>
                <p className="mt-2.5 text-sm leading-relaxed text-zinc-400">{body}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Deliverables & Standards Showcase */}
        <section id="deliverables" className="border-t border-white/[0.07] bg-[#080b11] py-16">
          <div className="mx-auto grid max-w-7xl gap-8 px-4 sm:px-6 lg:grid-cols-12 lg:items-center">
            <div className="space-y-5 lg:col-span-7">
              <div className="font-mono text-xs font-semibold uppercase tracking-wider text-emerald-400">
                Clean CAD Standards
              </div>
              <h2 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
                Deliver layered 3D breaklines without manual cleanup.
              </h2>
              <p className="max-w-xl text-sm leading-relaxed text-zinc-400">
                Every exported DXF preserves National CAD Standard layers and true 3D elevations in your chosen unit system — International Foot (`ft`), US Survey Foot (`sft`), or Metric (`m`).
              </p>

              <div className="grid gap-2.5 sm:grid-cols-2">
                {NCS_LAYERS.map((item) => (
                  <div
                    key={item.layer}
                    className="flex items-center justify-between rounded-lg border border-white/[0.08] bg-[#0b0f17] px-4 py-3 font-mono text-xs"
                  >
                    <div className="flex items-center gap-2.5">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: item.hex }} />
                      <span className="font-semibold text-zinc-100">{item.layer}</span>
                    </div>
                    <span className="text-[11px] text-zinc-400">{item.desc}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-white/[0.1] bg-[#0b0f17] p-6 lg:col-span-5">
              <div className="flex items-center justify-between font-mono text-xs text-zinc-400">
                <span className="flex items-center gap-2 text-zinc-200">
                  <Sliders className="h-4 w-4 text-cyan-400" /> Interactive 3D QA Studio
                </span>
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              </div>
              <p className="mt-3 text-sm leading-relaxed text-zinc-400">
                Open either sample corridor in the browser-based Studio to test 1:1 transverse section editing, corner snapping, and instant DXF / GeoJSON exports with zero installation.
              </p>
              <div className="mt-5 flex flex-col gap-2.5">
                <Link
                  href="/studio?demo=co_intersection"
                  className="flex items-center justify-between rounded-lg bg-emerald-400 px-4 py-2.5 text-xs font-semibold text-black transition-colors hover:bg-emerald-300"
                >
                  <span>Open Signalized Intersection in Studio</span>
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  href="/studio?demo=x_nw_02"
                  className="flex items-center justify-between rounded-lg border border-white/15 bg-[#101622] px-4 py-2.5 font-mono text-xs text-zinc-200 transition-colors hover:border-white/30"
                >
                  <span className="flex items-center gap-2"><Layers className="h-3.5 w-3.5 text-cyan-400" /> Open Urban Median Corridor</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
                <Link
                  href="/studio?demo=v_w_03"
                  className="flex items-center justify-between rounded-lg border border-white/15 bg-[#101622] px-4 py-2.5 font-mono text-xs text-zinc-200 transition-colors hover:border-white/30"
                >
                  <span className="flex items-center gap-2"><Layers className="h-3.5 w-3.5 text-amber-400" /> Open Arterial Corridor</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-white/[0.07] bg-[#05070a] py-8">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-4 px-4 font-mono text-xs text-zinc-500 sm:flex-row sm:items-center sm:px-6">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-zinc-300">surv.ai</span>
            <span>· Production LiDAR to CAD Platform</span>
          </div>
          <div className="flex flex-wrap items-center gap-5">
            <Link href="/studio" className="text-zinc-300 hover:text-emerald-300">3D Studio</Link>
            <a href="/demo/alta_survey_complete.dxf" download className="hover:text-white">Sample DXF</a>
            <a
              href={WANDB_REPORT_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-zinc-300"
            >
              Engineering Log <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
