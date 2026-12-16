import React from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Download, Layers, Sliders } from "lucide-react";

import { SurvLogoMark, TopoContourBackdrop } from "@/components/brand/SurvLogoMark";
import { InteractiveHero3D } from "@/components/marketing/InteractiveHero3D";

const PIPELINE_STAGES = [
  {
    step: "01",
    title: "Bring your scan",
    body: "Mobile SLAM, terrestrial or drone scans in .LAS or .LAZ. Set the coordinate system and units up front — international foot, US survey foot or meters — so nothing gets converted by accident.",
  },
  {
    step: "02",
    title: "Extract",
    body: "The model classifies the cloud, builds bare earth, separates curb breaklines and finds roadway assets top to bottom, poles and sign faces included.",
  },
  {
    step: "03",
    title: "Model",
    body: "Every feature becomes real 3D geometry: curb lines, white and yellow striping, crosswalks, lights, signals, signs, hydrants and manholes.",
  },
  {
    step: "04",
    title: "Check & export",
    body: "Cut 1:1 cross sections, fix any node by hand, then export layered R2018 DXF and GeoJSON.",
  },
] as const;

const VALUE_CARDS = [
  {
    value: "10× faster",
    label: "LiDAR-to-CAD turnaround",
    detail: "Dense mobile, terrestrial or drone scans become complete roadway and utility linework in minutes. Drafters check what the model found instead of tracing it.",
  },
  {
    value: "The whole street",
    label: "One pass, every layer",
    detail: "Curbs, striping, crosswalks, lights, signals, signs, hydrants and manholes come out of the same scan together.",
  },
  {
    value: "Opens clean",
    label: "Standard layers and units",
    detail: "R2018 DXF with National CAD Standard layers, survey blocks and $INSUNITS set for ft, US ft or m.",
  },
  {
    value: "A person signs off",
    label: "Section-by-section QA",
    detail: "Nothing ships until someone has looked at it in true-scale cross section and approved it.",
  },
] as const;

const NCS_LAYERS = [
  { layer: "V-ROAD-CURB-*", desc: "Edge of pavement, flowline, top and bottom of curb", hex: "#10b981" },
  { layer: "V-ROAD-MRKG-WHT/YLW", desc: "Lane lines and centerlines", hex: "#eab308" },
  { layer: "V-ROAD-MRKG-XWLK", desc: "Crosswalks, stop bars and arrows", hex: "#141210" },
  { layer: "V-LITE-POLE / V-ROAD-SGNL", desc: "Streetlights and signals", hex: "#EB5E28" },
  { layer: "V-ROAD-SIGN / V-UTIL-POLE", desc: "Signs and utility poles", hex: "#0284c7" },
  { layer: "V-UTIL-HYDR / V-UTIL-MHOL", desc: "Hydrants, inlets and manholes", hex: "#dc2626" },
] as const;

const PRINCIPLES_CHIPS = [
  "LAS / LAZ IN",
  "DXF + GEOJSON OUT",
  "NCS LAYERS",
  "FT · US FT · M",
  "RUNS IN THE BROWSER",
] as const;

export default function LandingPage() {
  return (
    <div className="relative min-h-screen bg-[#FAF8F4] text-[#141210] selection:bg-[#EB5E28]/20 selection:text-[#141210]">
      <TopoContourBackdrop />

      {/* Sticky Architectural Navigation */}
      <header className="sticky top-0 z-50 border-b border-[#DCD6CC] bg-[#FAF8F4]/92 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-2 px-4 sm:px-6">
          <Link href="/" className="flex items-center gap-2.5">
            <SurvLogoMark className="h-7 w-auto text-[#141210]" strokeWidth={10.5} />
            <span className="text-base font-bold tracking-tight text-[#141210]">surv.ai</span>
            <span className="hidden rounded-full border border-[#EB5E28]/35 bg-[#FDEAE2] px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-[#EB5E28] sm:inline-block">
              SPATIAL PLATFORM
            </span>
          </Link>

          <nav className="hidden items-center gap-7 text-xs font-medium text-[#6D665E] md:flex">
            <a href="#interactive-3d" className="transition-colors hover:text-[#141210]">Interactive 3D</a>
            <a href="#pipeline" className="transition-colors hover:text-[#141210]">Pipeline</a>
            <a href="#deliverables" className="transition-colors hover:text-[#141210]">Deliverables</a>
          </nav>

          <div className="flex items-center gap-2">
            <a
              href="/demo/surv-ai-sample-corridor.dxf"
              download
              className="hidden items-center gap-1.5 rounded-lg border border-[#141210]/25 bg-white px-3 py-1.5 font-mono text-[11px] font-medium text-[#141210] transition-colors hover:border-[#141210] sm:inline-flex"
            >
              <Download className="h-3.5 w-3.5 text-[#EB5E28]" /> Sample DXF
            </a>
            <Link
              href="/studio"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#141210] px-3.5 py-1.5 text-xs font-semibold text-[#FAF8F4] transition-colors hover:bg-[#EB5E28]"
            >
              Launch Studio <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </header>

      <main className="relative z-10">
        {/* Hero Section */}
        <section id="interactive-3d" className="mx-auto max-w-7xl px-4 pt-6 pb-12 sm:px-6 lg:pt-10 lg:pb-16">
          {/* Top Architectural Registration Strip */}
          <div className="mb-6 flex flex-wrap items-center justify-between gap-2 border-b border-[#DCD6CC] pb-3 font-mono text-[10px] uppercase tracking-wider text-[#6D665E]">
            <div className="flex items-center gap-2">
              <span className="font-bold text-[#141210]">+</span>
              <span className="h-px w-5 bg-[#EB5E28]" />
              <span className="font-semibold text-[#EB5E28]">LIDAR → CAD</span>
            </div>
            <div className="flex items-center gap-1.5 font-mono text-[10px] text-[#6D665E]">
              <span>Civil 3D · DXF · GeoJSON</span>
              <span className="hidden font-bold text-[#141210] sm:inline">+</span>
            </div>
          </div>

          <div className="mb-7 grid gap-6 lg:grid-cols-12 lg:items-end">
            <div className="lg:col-span-7">
              <h1 className="text-3xl font-extrabold tracking-tight text-[#141210] sm:text-5xl lg:leading-[1.05]">
                Point clouds in. Civil 3D linework out.
              </h1>
              <p className="mt-3.5 max-w-2xl text-sm leading-relaxed text-[#3F3B36] sm:text-base">
                surv.ai pulls curbs, striping, crosswalks, poles, signals, signs and utilities out of your LiDAR scans and hands you survey-grade 3D linework on standard CAD layers. Your team checks it in section and exports. No tracing.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 lg:col-span-5 lg:justify-end">
              <Link
                href="/studio"
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#141210] px-5 py-3 text-sm font-semibold text-[#FAF8F4] shadow-sm transition-colors hover:bg-[#EB5E28] sm:flex-none"
              >
                Open the Studio <ArrowRight className="h-4 w-4" />
              </Link>
              <a
                href="/demo/surv-ai-sample-corridor.dxf"
                download
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl border-[1.5px] border-[#141210] bg-white px-4 py-3 font-mono text-xs font-semibold text-[#141210] transition-colors hover:bg-[#F3EFE7] sm:flex-none"
              >
                <Download className="h-4 w-4 text-[#EB5E28]" /> Download a sample DXF
              </a>
            </div>
          </div>

          <InteractiveHero3D />
        </section>

        {/* 4-Stage Architectural Pipeline */}
        <section id="pipeline" className="border-y border-[#DCD6CC] bg-[#F3EFE7]/75 py-12 sm:py-16">
          <div className="mx-auto max-w-7xl px-4 sm:px-6">
            <div className="mb-8 flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
              <div>
                <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-[#EB5E28]">
                  <span className="h-px w-4 bg-[#EB5E28]" />
                  <span>How it works</span>
                </div>
                <h2 className="mt-2 text-2xl font-bold tracking-tight text-[#141210] sm:text-3xl">
                  From scan to checked linework in four steps.
                </h2>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {PIPELINE_STAGES.map((stage) => (
                <div
                  key={stage.step}
                  className="flex flex-col justify-between rounded-2xl border-[1.5px] border-[#141210] bg-white p-5 shadow-[0_6px_20px_rgba(20,18,16,0.04)]"
                >
                  <div>
                    <div className="flex items-center justify-between border-b border-[#ECE6DC] pb-2.5">
                      <span className="font-mono text-xs font-bold text-[#EB5E28]">
                        {stage.step} · {stage.title}
                      </span>
                    </div>
                    <p className="mt-3 text-xs leading-relaxed text-[#3F3B36] sm:text-sm">
                      {stage.body}
                    </p>
                  </div>
                </div>
              ))}
            </div>

            {/* Proof Cards Strip */}
            <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {VALUE_CARDS.map((card) => (
                <div
                  key={card.label}
                  className="rounded-xl border border-[#DCD6CC] bg-white/90 p-5"
                >
                  <div className="font-mono text-2xl font-bold tracking-tight text-[#EB5E28] sm:text-3xl">
                    {card.value}
                  </div>
                  <div className="mt-1 text-sm font-bold text-[#141210]">{card.label}</div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#6D665E]">{card.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Deliverables & Standards Showcase */}
        <section id="deliverables" className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-16">
          <div className="grid gap-8 lg:grid-cols-12 lg:items-center">
            <div className="space-y-5 lg:col-span-7">
              <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-[#EB5E28]">
                <span className="h-px w-4 bg-[#EB5E28]" />
                <span>What you get</span>
              </div>
              <h2 className="text-2xl font-bold tracking-tight text-[#141210] sm:text-3xl">
                Layered 3D linework that drops straight into Civil 3D.
              </h2>
              <p className="max-w-xl text-sm leading-relaxed text-[#3F3B36]">
                Every DXF keeps National CAD Standard layer names and true elevations in the units you chose: international foot (<code className="font-mono text-xs font-semibold">ft</code>), US survey foot (<code className="font-mono text-xs font-semibold">US ft</code>) or meters (<code className="font-mono text-xs font-semibold">m</code>). Open it and start designing — no relayering, no flattened lines to fix.
              </p>

              <div className="grid gap-2.5 sm:grid-cols-2">
                {NCS_LAYERS.map((item) => (
                  <div
                    key={item.layer}
                    className="flex items-center justify-between gap-2 rounded-xl border border-[#DCD6CC] bg-white px-4 py-3 font-mono text-xs"
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span
                        className="h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: item.hex }}
                      />
                      <span className="truncate font-semibold text-[#141210]">{item.layer}</span>
                    </div>
                    <span className="text-right text-[11px] text-[#6D665E]">{item.desc}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border-[1.5px] border-[#141210] bg-white p-6 shadow-[0_12px_36px_rgba(20,18,16,0.06)] lg:col-span-5">
              <div className="flex items-center justify-between font-mono text-xs">
                <span className="flex items-center gap-2 font-semibold text-[#141210]">
                  <Sliders className="h-4 w-4 text-[#EB5E28]" /> Try it in your browser
                </span>
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="mt-3 text-sm leading-relaxed text-[#3F3B36]">
                Open a sample corridor, cut sections, snap corners and export DXF or GeoJSON. Works on desktop and phone. Nothing to install.
              </p>
              <div className="mt-5 flex flex-col gap-2.5">
                <Link
                  href="/studio?demo=co_intersection"
                  className="flex items-center justify-between rounded-xl bg-[#141210] px-4 py-3 text-xs font-semibold text-[#FAF8F4] transition-colors hover:bg-[#EB5E28]"
                >
                  <span>Signalized intersection</span>
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  href="/studio?demo=x_nw_02"
                  className="flex items-center justify-between rounded-xl border border-[#DCD6CC] bg-[#FAF8F4] px-4 py-3 font-mono text-xs font-medium text-[#141210] transition-colors hover:border-[#141210]"
                >
                  <span className="flex items-center gap-2">
                    <Layers className="h-3.5 w-3.5 text-[#EB5E28]" /> Urban median
                  </span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
                <Link
                  href="/studio?demo=v_w_03"
                  className="flex items-center justify-between rounded-xl border border-[#DCD6CC] bg-[#FAF8F4] px-4 py-3 font-mono text-xs font-medium text-[#141210] transition-colors hover:border-[#141210]"
                >
                  <span className="flex items-center gap-2">
                    <Layers className="h-3.5 w-3.5 text-[#EB5E28]" /> Arterial corridor
                  </span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
            </div>
          </div>
        </section>

        {/* Principles Strip */}
        <section className="border-t border-[#DCD6CC] bg-[#F3EFE7]/80 py-4">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-center gap-x-6 gap-y-2 px-4 font-mono text-[10px] font-semibold tracking-widest text-[#3F3B36] sm:px-6">
            {PRINCIPLES_CHIPS.map((item, idx) => (
              <React.Fragment key={item}>
                <span>{item}</span>
                {idx < PRINCIPLES_CHIPS.length - 1 && (
                  <span className="hidden text-[#C8C0B4] sm:inline">|</span>
                )}
              </React.Fragment>
            ))}
          </div>
        </section>

        {/* Closing CTA Section */}
        <section className="border-t border-[#DCD6CC] bg-[#FAF8F4] py-12 sm:py-16">
          <div className="mx-auto grid max-w-7xl gap-6 px-4 sm:px-6 lg:grid-cols-12 lg:items-end">
            <div className="lg:col-span-7">
              <h2 className="text-2xl font-bold tracking-tight text-[#141210] sm:text-3xl">
                Have a corridor you need drawn?
              </h2>
              <p className="mt-3 max-w-2xl text-sm leading-relaxed text-[#3F3B36] sm:text-base">
                Send us a scan. We&apos;ll run it through surv.ai and send back the layered DXF so you can judge the linework yourself.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 lg:col-span-5 lg:justify-end">
              <a
                href="mailto:adam@surv.ai?subject=Scan%20for%20surv.ai"
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#141210] px-5 py-3 text-sm font-semibold text-[#FAF8F4] shadow-sm transition-colors hover:bg-[#EB5E28] sm:flex-none"
              >
                Send a scan <ArrowRight className="h-4 w-4" />
              </a>
              <Link
                href="/studio/"
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl border-[1.5px] border-[#141210] bg-white px-4 py-3 font-mono text-xs font-semibold text-[#141210] transition-colors hover:bg-[#F3EFE7] sm:flex-none"
              >
                Open the Studio
              </Link>
            </div>
          </div>
        </section>
      </main>

      <footer className="relative z-10 border-t border-[#DCD6CC] bg-[#FAF8F4] py-7">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-4 px-4 font-mono text-xs text-[#6D665E] sm:flex-row sm:items-center sm:px-6">
          <div className="flex items-center gap-2.5">
            <SurvLogoMark className="h-5 w-auto text-[#141210]" strokeWidth={11} />
            <span className="font-bold text-[#141210]">surv.ai</span>
            <span>· Make the world computationally accessible.</span>
          </div>
          <div className="flex flex-wrap items-center gap-5">
            <Link href="/studio" className="font-semibold text-[#141210] hover:text-[#EB5E28]">
              Studio
            </Link>
            <a href="/demo/surv-ai-sample-corridor.dxf" download className="hover:text-[#141210]">
              Sample DXF
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
