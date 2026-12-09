import React from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Compass, Cpu, Download, ExternalLink, Layers, Ruler, ShieldCheck, Sliders } from "lucide-react";

import { InteractiveHero3D } from "@/components/marketing/InteractiveHero3D";
import { FieldGallery } from "@/components/marketing/FieldGallery";

const WANDB_REPORT_URL =
  "https://forge.coreweave.com/wandb/geringeradam/surv-ai/reports/SurvAI-From-Raw-Mobile-LiDAR-to-Survey-Grade-3D-Curbs-ALTA-NSPS-Linework-Gen-8-Status---VmlldzoxODQyNDE1Ng==";

const METRICS = [
  {
    value: "80.9%",
    label: "4-Line F1 @ 0.49 ft",
    detail: "0.49 ft · 0.49 sft · 15 cm tolerance (g8-bayes-110, 3-Line: 80.4%) — label agreement",
    accent: "text-emerald-400",
  },
  {
    value: "0.056 ft",
    label: "Bare-Earth DTM MAE",
    detail: "0.056 ft · 0.056 sft · 1.71 cm MDSFormer ground-elevation residual",
    accent: "text-cyan-400",
  },
  {
    value: "-41%",
    label: "Breaks / 328 ft",
    detail: "328 ft · 328 sft · 100 m continuity with 99.24% EOP → FL → TOC → BOC order",
    accent: "text-amber-400",
  },
  {
    value: "0.066 ft",
    label: "One-Sided Corner Lock",
    detail: "0.066 ft · 0.066 sft · 2.0 cm deterministic V3 judge snap to concrete edges",
    accent: "text-fuchsia-400",
  },
] as const;

const PIPELINE_STAGES = [
  {
    step: "01",
    title: "PTv3 + Bare-Earth DTM Semantics",
    subtitle: "Learned Surface Proposal",
    body: "Point Transformer V3 fused with bare-earth DTM elevation residuals classifies road asphalt, gutter, concrete curb head, sidewalk, driveways, and foliage across dense mobile LiDAR tiles.",
    Icon: Cpu,
  },
  {
    step: "02",
    title: "Deterministic V3 Corner Judge",
    subtitle: "Rule-Based Geometric Lock",
    body: "Per-station transverse LiDAR profiles orient road vs. sidewalk cleanly, locking Flowline (-0.066 ft / 2 cm), Top of Curb (+0.066 ft / 2 cm), and coupled Back of Curb (+0.49 ft / 15 cm).",
    Icon: Sliders,
  },
  {
    step: "03",
    title: "Surveyor HITL Studio & NCS DXF",
    subtitle: "Human Verification & Sign-Off",
    body: "Inspect X-ray breaklines in WebGL2, drag nodes directly in 1:1 transverse section, review AI Proposed vs. Surveyor Verified provenance, and export R2018 DXF / GeoJSON.",
    Icon: Ruler,
  },
] as const;

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-[#06080c] text-zinc-100 selection:bg-emerald-500/30 selection:text-emerald-200">
      {/* Subtle architectural grid backdrop */}
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 bg-[linear-gradient(to_right,rgba(255,255,255,0.025)_1px,transparent_1px),linear-gradient(to_bottom,rgba(255,255,255,0.025)_1px,transparent_1px)] bg-[size:64px_64px]"
      />

      {/* Sticky Navigation */}
      <header className="sticky top-0 z-50 border-b border-white/[0.07] bg-[#06080c]/85 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5">
            <span className="flex h-7 w-7 items-center justify-center rounded-md border border-emerald-400/40 bg-emerald-500/15 font-mono text-xs font-bold text-emerald-300">
              S
            </span>
            <span className="text-sm font-bold tracking-tight text-white">surv.ai</span>
            <span className="hidden rounded border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[10px] text-zinc-400 sm:inline-block">
              LiDAR → CAD STUDIO
            </span>
          </Link>

          <nav className="hidden items-center gap-7 text-xs font-medium text-zinc-400 md:flex">
            <a href="#live-3d" className="transition-colors hover:text-white">Live 3D</a>
            <a href="#benchmarks" className="transition-colors hover:text-white">Benchmarks</a>
            <a href="#pipeline" className="transition-colors hover:text-white">Architecture</a>
            <a href="#gallery" className="transition-colors hover:text-white">Field Gallery</a>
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
              Open 3D Studio <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </header>

      <main className="relative z-10">
        {/* Hero Section */}
        <section id="live-3d" className="mx-auto max-w-7xl px-4 pt-10 pb-14 sm:px-6 lg:pt-14">
          <div className="mb-8 grid gap-8 lg:grid-cols-12 lg:items-end">
            <div className="lg:col-span-7">
              <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-emerald-400/30 bg-emerald-400/10 px-3 py-1 font-mono text-[11px] text-emerald-300">
                <Compass className="h-3.5 w-3.5" />
                <span>Gen-8 PTv3+DTM · V3 0.066 ft (2 cm) Corner Judge · ft → sft → m</span>
              </div>
              <h1 className="text-3xl font-bold tracking-tight text-white sm:text-5xl lg:leading-[1.08]">
                Mobile LiDAR to Vectorized ALTA Breaklines.
              </h1>
              <p className="mt-4 max-w-2xl text-sm leading-relaxed text-zinc-400 sm:text-base">
                Neural surface semantics propose where pavement meets curb; deterministic transverse profiles lock{" "}
                <span className="font-mono text-amber-300">EOP</span>,{" "}
                <span className="font-mono text-cyan-300">FL</span>,{" "}
                <span className="font-mono text-emerald-300">TOC</span>, and{" "}
                <span className="font-mono text-fuchsia-300">BOC</span> onto concrete geometry, and a licensed surveyor reviews every vertex in 1:1 cross-section before DXF sign-off.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3 lg:col-span-5 lg:justify-end">
              <Link
                href="/studio"
                className="inline-flex items-center gap-2 rounded-lg bg-white px-5 py-2.5 text-sm font-semibold text-black shadow-lg transition-colors hover:bg-emerald-300"
              >
                Launch Interactive Studio <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                href="/studio?demo=v_w_03"
                className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-[#0c1018] px-4 py-2.5 font-mono text-xs font-medium text-zinc-200 transition-colors hover:border-white/30 hover:bg-[#131823]"
              >
                <Layers className="h-4 w-4 text-cyan-400" /> Inspect V_W_03 Tile
              </Link>
              <a
                href={WANDB_REPORT_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/35 bg-amber-400/10 px-4 py-2.5 font-mono text-xs font-medium text-amber-300 transition-colors hover:border-amber-400/70 hover:bg-amber-400/20"
              >
                Live W&amp;B Report <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
          </div>

          <InteractiveHero3D />
        </section>

        {/* Benchmarks Strip + Engineering Honesty */}
        <section id="benchmarks" className="border-y border-white/[0.07] bg-[#080b11]">
          <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {METRICS.map((m) => (
                <div key={m.label} className="rounded-xl border border-white/[0.08] bg-[#0b0f17] p-5">
                  <div className={`font-mono text-3xl font-bold tracking-tight ${m.accent}`}>{m.value}</div>
                  <div className="mt-1.5 text-sm font-semibold text-white">{m.label}</div>
                  <p className="mt-1.5 text-xs leading-relaxed text-zinc-400">{m.detail}</p>
                </div>
              ))}
            </div>

            <div className="mt-6 flex flex-col gap-3 rounded-xl border border-amber-500/25 bg-amber-500/[0.06] px-5 py-4 text-xs text-zinc-300 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-start gap-3">
                <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <div>
                  <span className="font-semibold text-amber-300">Engineering Guardrails (ADR-002 / ADR-003):</span>{" "}
                  F1 @ 0.49 ft (0.49 sft · 15 cm) measures label agreement, not ALTA/NSPS RPP survey certification (0.066 ft + 50 ppm · 0.066 sft · 2 cm requires independent survey control). Outputs run in{" "}
                  <span className="font-mono text-zinc-100">Local SLAM (ft → sft → m)</span> with explicit{" "}
                  <span className="font-mono text-rose-300">AI Proposed — Uncertified</span> vs.{" "}
                  <span className="font-mono text-emerald-300">Surveyor Verified</span> sign-off.
                </div>
              </div>
              <a
                href={WANDB_REPORT_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex shrink-0 items-center gap-1.5 rounded border border-amber-400/35 bg-amber-400/10 px-2.5 py-1 font-mono text-[10px] font-semibold text-amber-300 transition-colors hover:border-amber-400/70 hover:text-amber-200"
              >
                Live Public W&amp;B Report (Auto-Updated Weekly) <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          </div>
        </section>

        {/* 3-Stage Pipeline Architecture */}
        <section id="pipeline" className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
          <div className="mb-10 max-w-2xl">
            <div className="font-mono text-xs font-semibold uppercase tracking-wider text-cyan-400">AI Proposes · Deterministic Judge Decides</div>
            <h2 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
              Built for real engineering CAD workflows, not black-box demos.
            </h2>
          </div>

          <div className="grid gap-6 lg:grid-cols-3">
            {PIPELINE_STAGES.map(({ step, title, subtitle, body, Icon }) => (
              <div key={step} className="rounded-xl border border-white/[0.08] bg-[#0a0d14] p-6">
                <div className="mb-4 flex items-center justify-between">
                  <span className="font-mono text-xs font-bold text-zinc-500">STAGE {step}</span>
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

        {/* Field Evaluation Visual Gallery */}
        <section id="gallery" className="border-t border-white/[0.07] bg-[#080b11] py-16">
          <div className="mx-auto max-w-7xl px-4 sm:px-6">
            <div className="mb-8 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
              <div>
                <div className="font-mono text-xs font-semibold uppercase tracking-wider text-emerald-400">Held-Out GX1 Field Tiles</div>
                <h2 className="mt-2 text-2xl font-bold tracking-tight text-white sm:text-3xl">
                  Inspect cross-sections, semantics, and NCS sheet deliverables.
                </h2>
              </div>
              <a
                href="/demo/alta_survey_complete.dxf"
                download
                className="inline-flex items-center gap-2 rounded-md border border-white/15 bg-[#0e131d] px-3.5 py-2 font-mono text-xs text-zinc-200 hover:border-emerald-400/50"
              >
                <CheckCircle2 className="h-4 w-4 text-emerald-400" /> Download Sample ALTA DXF
              </a>
            </div>
            <FieldGallery />
          </div>
        </section>
      </main>

      <footer className="border-t border-white/[0.07] bg-[#05070a] py-8">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-4 px-4 font-mono text-xs text-zinc-500 sm:flex-row sm:items-center sm:px-6">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-zinc-300">surv.ai</span>
            <span>· GX1 Mobile LiDAR → ALTA/NSPS CAD Pipeline</span>
          </div>
          <div className="flex flex-wrap items-center gap-5">
            <Link href="/studio" className="text-zinc-300 hover:text-emerald-300">3D Studio</Link>
            <a
              href={WANDB_REPORT_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-amber-300 hover:text-amber-200"
            >
              Public W&amp;B Report <ExternalLink className="h-3 w-3" />
            </a>
            <a href="/demo/alta_survey_complete.dxf" download className="hover:text-white">alta_survey_complete.dxf</a>
            <span>ADR-002 / ADR-003 Compliant</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
