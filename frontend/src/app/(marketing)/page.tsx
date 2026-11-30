import Link from "next/link";
import {
  ArrowRight,
  Box,
  BrainCircuit,
  Cpu,
  Database,
  FileCode2,
  GitCompare,
  Layers,
  Spline,
} from "lucide-react";

const MODULES = [
  {
    code: "01",
    title: "3D Point & Vector Annotator",
    desc: "Spherical 3D brush, 2D frustum lasso, tight OBB auto-fit, KD-tree snapping, 90° orthogonal building corner tracing, and direct vertex editing.",
    href: "/studio",
    icon: Spline,
  },
  {
    code: "02",
    title: "PyTorch CNN Training Lab",
    desc: "Train PointNet++ and VoxelUNet3D on custom LAS/LAZ tiles or adapted Toronto-3D / Semantic3D / SemanticKITTI splits with CUDA AMP.",
    href: "/training",
    icon: BrainCircuit,
  },
  {
    code: "03",
    title: "ONNX Runtime GPU Serving",
    desc: "Automatic static-graph .onnx export on completion with CUDA/CPU sliding-window inference and per-block latency benchmarking.",
    href: "/models",
    icon: Cpu,
  },
  {
    code: "04",
    title: "CAD Vectorization & HITL Sync",
    desc: "Extract curb flowlines, catenary wires, utility poles, and building polygons to NCS R2010 DXF, then project human edits back to training labels.",
    href: "/studio",
    icon: FileCode2,
  },
];

export default function HomePage() {
  return (
    <div className="min-h-screen bg-black text-zinc-100">
      {/* Top Workstation Header */}
      <header className="border-b border-[#222225] bg-[#0a0a0a]">
        <div className="mx-auto flex h-12 max-w-6xl items-center justify-between px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-7 w-7 items-center justify-center rounded-sm border border-[#323238] bg-[#111113] font-mono text-[10px] font-bold text-zinc-100">
              S.AI
            </div>
            <span className="font-mono text-sm font-bold tracking-wider">SURV.AI</span>
            <span className="hidden rounded-sm border border-[#222225] bg-black px-2 py-0.5 font-mono text-[10px] text-zinc-400 sm:inline-block">
              LIDAR ML WORKSTATION
            </span>
          </div>

          <nav className="flex items-center gap-5 font-mono text-xs text-zinc-400">
            <Link href="/studio" className="hover:text-zinc-100">
              Studio
            </Link>
            <Link href="/datasets" className="hover:text-zinc-100">
              Datasets
            </Link>
            <Link href="/training" className="hover:text-zinc-100">
              Training
            </Link>
            <Link href="/models" className="hover:text-zinc-100">
              Models
            </Link>
            <Link
              href="/studio"
              className="flex items-center gap-1.5 rounded-sm bg-amber-600 px-3 py-1.5 font-semibold text-black hover:bg-amber-500"
            >
              Open Studio <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </nav>
        </div>
      </header>

      {/* Main Technical Overview */}
      <main className="mx-auto max-w-6xl px-6 py-14">
        <div className="grid gap-10 border-b border-[#222225] pb-12 lg:grid-cols-5 lg:items-start">
          <div className="space-y-5 lg:col-span-3">
            <div className="inline-block rounded-sm border border-[#222225] bg-[#0a0a0a] px-2.5 py-1 font-mono text-[11px] text-amber-400">
              POINT CLOUD LABELING • PYTORCH TRAINING • ONNX INFERENCE
            </div>

            <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
              LiDAR Feature Extraction &amp; Custom 3D CNN Tooling.
            </h1>

            <p className="max-w-xl text-sm leading-relaxed text-zinc-400">
              Inspect raw LAS/LAZ point clouds in WebGL2, label classes and CAD vectors with
              snapping and elevation cross-sections, train custom PyTorch architectures on your
              GPU, and serve inference via ONNX Runtime.
            </p>

            <div className="flex flex-wrap gap-3 pt-1">
              <Link
                href="/studio"
                className="flex items-center gap-2 rounded-sm bg-amber-600 px-5 py-2.5 font-mono text-xs font-semibold text-black hover:bg-amber-500"
              >
                <Box className="h-4 w-4" /> Open 3D Studio
              </Link>
              <Link
                href="/training"
                className="flex items-center gap-2 rounded-sm border border-[#323238] bg-[#0a0a0a] px-5 py-2.5 font-mono text-xs font-semibold text-zinc-200 hover:border-amber-600/60"
              >
                <BrainCircuit className="h-4 w-4 text-amber-500" /> Training Lab
              </Link>
            </div>
          </div>

          {/* Technical Spec Table */}
          <div className="rounded-sm border border-[#222225] bg-[#0a0a0a] p-4 lg:col-span-2">
            <div className="mb-3 border-b border-[#222225] pb-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              System Architecture
            </div>
            <div className="space-y-2 font-mono text-xs">
              <div className="flex justify-between border-b border-[#18181b] pb-1.5">
                <span className="text-zinc-500">Backbones</span>
                <span className="text-zinc-200">VoxelUNet3D / PointNet++</span>
              </div>
              <div className="flex justify-between border-b border-[#18181b] pb-1.5">
                <span className="text-zinc-500">Serving</span>
                <span className="text-amber-400">ONNX Runtime (CUDA / CPU)</span>
              </div>
              <div className="flex justify-between border-b border-[#18181b] pb-1.5">
                <span className="text-zinc-500">Inspection</span>
                <span className="text-zinc-200">2D Profile Slice + HITL Diff</span>
              </div>
              <div className="flex justify-between border-b border-[#18181b] pb-1.5">
                <span className="text-zinc-500">QA Loop</span>
                <span className="text-zinc-200">Cohen&apos;s Kappa + CAD→Label Sync</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Deliverables</span>
                <span className="text-zinc-200">NCS DXF / GeoJSON / LAS 1.4</span>
              </div>
            </div>
          </div>
        </div>

        {/* Workspace Modules Grid */}
        <div className="mt-10 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {MODULES.map((m) => {
            const Icon = m.icon;
            return (
              <Link
                key={m.code}
                href={m.href}
                className="group rounded-sm border border-[#222225] bg-[#0a0a0a] p-4 transition-colors hover:border-amber-600/60"
              >
                <div className="mb-3 flex items-center justify-between">
                  <Icon className="h-4 w-4 text-amber-500" />
                  <span className="font-mono text-[10px] text-zinc-600">{m.code}</span>
                </div>
                <h2 className="text-sm font-semibold text-zinc-100 group-hover:text-amber-400">
                  {m.title}
                </h2>
                <p className="mt-1.5 text-xs leading-relaxed text-zinc-500">{m.desc}</p>
              </Link>
            );
          })}
        </div>

        <div className="mt-8 grid gap-4 md:grid-cols-3">
          <Link
            href="/datasets"
            className="flex items-center justify-between rounded-sm border border-[#222225] bg-[#0a0a0a] px-4 py-3 hover:border-[#323238]"
          >
            <div className="flex items-center gap-3">
              <Database className="h-4 w-4 text-zinc-400" />
              <span className="font-mono text-xs text-zinc-200">Dataset Builder</span>
            </div>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
          </Link>
          <Link
            href="/studio"
            className="flex items-center justify-between rounded-sm border border-[#222225] bg-[#0a0a0a] px-4 py-3 hover:border-[#323238]"
          >
            <div className="flex items-center gap-3">
              <GitCompare className="h-4 w-4 text-zinc-400" />
              <span className="font-mono text-xs text-zinc-200">Multi-Annotator QA</span>
            </div>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
          </Link>
          <Link
            href="/models"
            className="flex items-center justify-between rounded-sm border border-[#222225] bg-[#0a0a0a] px-4 py-3 hover:border-[#323238]"
          >
            <div className="flex items-center gap-3">
              <Layers className="h-4 w-4 text-zinc-400" />
              <span className="font-mono text-xs text-zinc-200">Model Registry &amp; Benchmarks</span>
            </div>
            <ArrowRight className="h-3.5 w-3.5 text-zinc-600" />
          </Link>
        </div>
      </main>
    </div>
  );
}
