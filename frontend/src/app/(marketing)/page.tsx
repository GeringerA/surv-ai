import React from "react";
import Link from "next/link";
import { ArrowRight, CheckCircle2, Download, Layers, Sliders } from "lucide-react";

import { SurvLogoMark, TopoContourBackdrop } from "@/components/brand/SurvLogoMark";
import { InteractiveHero3D } from "@/components/marketing/InteractiveHero3D";

const PIPELINE_STAGES = [
  {
    step: "01",
    title: "Bring your scan",
    body: "Mobile SLAM, terrestrial or drone scans in .LAS or .LAZ. Set the coordinate system and units up front — international foot, US survey foot or meters — so nothing shifts or converts by accident.",
  },
  {
    step: "02",
    title: "Extract",
    body: "The model classifies the cloud, builds bare-earth digital terrain models, locates property monuments and control, and isolates industrial objects, structures, utilities and site features.",
  },
  {
    step: "03",
    title: "Model",
    body: "Every feature becomes real 3D geometry: DTM surfaces and contours, property monuments, industrial equipment, building outlines, utilities, curbs, sidewalks and pavement markings.",
  },
  {
    step: "04",
    title: "Check & export",
    body: "Cut 1:1 cross sections, fix any vertex by hand, then export layered R2018 DXF and GeoJSON.",
  },
] as const;

const VALUE_CARDS = [
  {
    value: "10× faster",
    label: "LiDAR-to-CAD turnaround",
    detail: "Dense mobile, terrestrial or drone scans become bare-earth DTMs, site assets and 3D linework in minutes. Drafters check what the model found instead of tracing from scratch.",
  },
  {
    value: "Beyond corridors",
    label: "Topo, monuments, industrial & civil",
    detail: "Digital terrain models, property monuments, industrial objects, utilities, structures and roadway features come out of the same scan together.",
  },
  {
    value: "Opens clean",
    label: "Standard layers and units",
    detail: "R2018 DXF with National CAD Standard layers, survey blocks and $INSUNITS set for ft, US ft or m.",
  },
  {
    value: "A person signs off",
    label: "Section-by-section QA",
    detail: "Nothing ships until someone has inspected it in true-scale cross section against the raw cloud and approved it.",
  },
] as const;

const NCS_LAYERS = [
  { layer: "V-TOPO-MAJR / MINR", desc: "Bare-earth DTM, breaklines and contours", hex: "#10b981" },
  { layer: "V-PROP-MONU / CTRL", desc: "Property monuments and survey control", hex: "#EB5E28" },
  { layer: "V-INDL-EQPT / V-BLDG", desc: "Industrial objects, structures and walls", hex: "#141210" },
  { layer: "V-UTIL-HYDR / MHOL", desc: "Poles, hydrants, inlets and manholes", hex: "#dc2626" },
  { layer: "V-PVMT-SWLK / CURB", desc: "Curbs, curb cuts, ramps and sidewalks", hex: "#0284c7" },
  { layer: "V-ROAD-MRKG-*", desc: "Striping, crosswalks, stop bars and arrows", hex: "#eab308" },
] as const;

const PRINCIPLES_CHIPS = [
  "LAS / LAZ IN",
  "DTM · DXF · GEOJSON OUT",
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
            <a href="#your-data" className="transition-colors hover:text-[#141210]">Your data</a>
            <a href="#pipeline" className="transition-colors hover:text-[#141210]">Pipeline</a>
            <a href="#deliverables" className="transition-colors hover:text-[#141210]">Deliverables</a>
          </nav>

          <div className="flex items-center gap-2">
            <a
              href="/demo/surv-ai-sample-corridor.dxf"
              download
              className="hidden items-center gap-1.5 rounded-lg border border-[#141210]/25 bg-white px-3 py-1.5 font-mono text-[11px] font-medium text-[#141210] transition-colors hover:border-[#141210] lg:inline-flex"
            >
              <Download className="h-3.5 w-3.5 text-[#EB5E28]" /> Sample DXF
            </a>
            <Link
              href="/studio?demo=co_intersection&signup=login"
              className="hidden items-center rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#141210] transition-colors hover:text-[#EB5E28] sm:inline-flex"
            >
              Sign in
            </Link>
            <Link
              href="/studio?demo=co_intersection&signup=1"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#EB5E28] px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#141210]"
            >
              Start free workspace <ArrowRight className="h-3.5 w-3.5" />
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
              <span className="font-semibold text-[#EB5E28]">LIDAR → CAD · DTM</span>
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
                surv.ai turns raw LiDAR scans into survey-grade digital terrain models, property monuments, industrial objects, utilities and site linework on standard CAD layers. Your team checks it in section and exports. No tracing.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 lg:col-span-5 lg:justify-end">
              <Link
                href="/studio?demo=co_intersection&signup=1"
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#EB5E28] px-5 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#141210] sm:flex-none"
              >
                Create free workspace <ArrowRight className="h-4 w-4" />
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

          {/* Repositioned CTA directly under the live demo */}
          <div
            id="your-data"
            className="mt-6 scroll-mt-20 rounded-2xl border-[1.5px] border-[#141210] bg-white p-5 shadow-[0_12px_36px_rgba(20,18,16,0.06)] sm:p-7"
          >
            <div className="grid gap-5 lg:grid-cols-12 lg:items-center">
              <div className="lg:col-span-7">
                <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-[#EB5E28]">
                  <span className="h-px w-4 bg-[#EB5E28]" />
                  <span>Your data, not test data</span>
                </div>
                <h2 className="mt-1.5 text-xl font-bold tracking-tight text-[#141210] sm:text-2xl">
                  Done looking at test data? See it on your own.
                </h2>
                <p className="mt-2 max-w-2xl text-sm leading-relaxed text-[#3F3B36]">
                  Sample scans only show one site. Send us a real LAS or LAZ — topo and DTM, property monuments, industrial facility, site or corridor — and we&apos;ll run it through surv.ai and return the layered 3D DXF so you can judge it on your own control.
                </p>
                <p className="mt-2.5 font-mono text-[11px] text-[#6D665E]">
                  Mobile SLAM, terrestrial or drone · ft, US ft or m · Your scan stays private.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2.5 lg:col-span-5 lg:justify-end">
                <a
                  href="mailto:adam@surv.ai?subject=See%20surv.ai%20on%20my%20own%20data&body=Project%20type%20(topo%2FDTM%2C%20property%20monuments%2C%20industrial%2C%20site%2C%20or%20corridor)%3A%0ASensor%20%2F%20format%20(LAS%2FLAZ%2FE57)%3A%0AUnits%20(ft%2C%20US%20ft%2C%20or%20m)%3A"
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-[#EB5E28] px-5 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-[#141210] sm:flex-none"
                >
                  See it on your own data <ArrowRight className="h-4 w-4" />
                </a>
                <Link
                  href="/studio?demo=co_intersection&signup=1"
                  className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl border-[1.5px] border-[#141210] bg-[#FAF8F4] px-4 py-3 font-mono text-xs font-semibold text-[#141210] transition-colors hover:bg-[#F3EFE7] sm:flex-none"
                >
                  Create free workspace
                </Link>
              </div>
            </div>
          </div>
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
                  <Sliders className="h-4 w-4 text-[#EB5E28]" /> Spin up your survey workspace
                </span>
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="mt-3 text-sm leading-relaxed text-[#3F3B36]">
                Create a workspace with Google or work email. We preload the Colorado Springs intersection with shaded surfaces, curbs, crosswalks and DXF export so your team can inspect it in your own space.
              </p>
              <div className="mt-5 flex flex-col gap-2.5">
                <Link
                  href="/studio?demo=co_intersection&signup=1"
                  className="flex items-center justify-between rounded-xl bg-[#EB5E28] px-4 py-3 text-xs font-semibold text-white transition-colors hover:bg-[#141210]"
                >
                  <span>Launch intersection in your workspace</span>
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

      </main>

      <footer className="relative z-10 border-t border-[#DCD6CC] bg-[#FAF8F4] py-7">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-4 px-4 font-mono text-xs text-[#6D665E] sm:flex-row sm:items-center sm:px-6">
          <div className="flex items-center gap-2.5">
            <SurvLogoMark className="h-5 w-auto text-[#141210]" strokeWidth={11} />
            <span className="font-bold text-[#141210]">surv.ai</span>
            <span>· Make the world computationally accessible.</span>
          </div>
          <div className="flex flex-wrap items-center gap-5">
            <a
              href="mailto:adam@surv.ai?subject=See%20surv.ai%20on%20my%20own%20data"
              className="font-semibold text-[#EB5E28] hover:text-[#141210]"
            >
              See it on your own data
            </a>
            <Link href="/studio?demo=co_intersection&signup=1" className="font-semibold text-[#141210] hover:text-[#EB5E28]">
              Start workspace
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
