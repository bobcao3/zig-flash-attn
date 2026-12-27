import React, { useEffect, useMemo, useState } from "react";
import "./ops_perf_explorer.css";
import reportData from "./ops_perf_data.json";

type ViewId = "matrix" | "roofline" | "scaling" | "coverage";
type MetricMode = "throughput_sol" | "latency" | "sol_only";

interface DeviceSpec {
  id: string;
  name: string;
  short: string;
  arch: string;
  sm_arch: number;
  sms: number;
  l2_bytes: number;
  env: string;
  git_rev: string;
  timestamp_unix_s: number;
  bw: number;
  bf16: number;
  fp8: number;
  mxfp8: number;
  meas_bw: number | null;
  meas_bf16: number | null;
  meas_fp8: number | null;
}

interface CellResult {
  us: number;
  p95_us: number;
  tflops: number;
  gbps: number;
  pct_sol: number;
  t_sol_us: number;
  regime: string;
  freshness: string;
  git_rev: string;
  delta: number | null;
}

interface CaseRow {
  case_id: string;
  op: string;
  family: string;
  variant: string;
  shape: string;
  dynamic_group: string | null;
  dynamic_extent: number;
  compute_unit: string;
  flops: number;
  bytes: number;
  read_bytes: number;
  write_bytes: number;
  ai: number;
  results: Record<string, CellResult>;
}

interface CoverageRow {
  op: string;
  family: string;
  tests: number;
  benchmarks: number;
  devices_benched: string[];
}

interface ReportPayload {
  schema_version: number;
  generated_unix_s: number;
  cubins_checked: number;
  devices: DeviceSpec[];
  cases: CaseRow[];
  coverage: CoverageRow[];
}

const DATA = reportData as ReportPayload;
const FAM_ORDER = ["gemm", "attn", "norm", "quantize", "activations", "elementwise"];
const FAM_LABELS: Record<string, string> = {
  gemm: "GEMM & fused projections",
  attn: "FlashAttention",
  norm: "Normalization & RoPE",
  quantize: "FP8 / MXFP8 quantization",
  activations: "GLU activations",
  elementwise: "Elementwise & RNG",
};
const FAM_SHORT: Record<string, string> = {
  gemm: "GEMM",
  attn: "Attention",
  norm: "Norm",
  quantize: "Quantize",
  activations: "Activations",
  elementwise: "Elementwise",
};
const SERIES = [
  "var(--series-1)",
  "var(--series-2)",
  "var(--series-3)",
  "var(--series-4)",
  "var(--series-5)",
  "var(--series-6)",
];
const FAM_COLOR: Record<string, string> = {
  gemm: SERIES[0],
  attn: SERIES[1],
  norm: SERIES[2],
  quantize: SERIES[3],
  activations: SERIES[4],
  elementwise: SERIES[5],
};

function solFill(pct: number): string {
  if (pct >= 65) return "var(--tone-1)";
  if (pct >= 40) return "var(--tone-3)";
  return "var(--tone-2)";
}

function fmtUs(us: number): string {
  if (us >= 1000) return `${(us / 1000).toFixed(2)} ms`;
  if (us >= 100) return `${us.toFixed(1)} us`;
  return `${us.toFixed(2)} us`;
}

function fmtPrimary(c: CellResult): { val: string; unit: string } {
  if (c.regime === "mem_bw") {
    return {
      val: c.gbps >= 1000 ? Math.round(c.gbps).toLocaleString("en-US") : c.gbps.toFixed(0),
      unit: "GB/s",
    };
  }
  return {
    val: c.tflops >= 1000 ? Math.round(c.tflops).toLocaleString("en-US") : c.tflops.toFixed(1),
    unit: "TF/s",
  };
}

function regimeLabel(r: string): string {
  switch (r) {
    case "mem_bw": return "BW";
    case "bf16_tc": return "BF16 TC";
    case "fp8_tc": return "FP8 TC";
    case "mxfp8_tc": return "MXFP8 TC";
    default: return r;
  }
}

function cleanVariant(row: CaseRow): string {
  return row.variant
    .replace("block128_swizzled_e8m0", "blk128·e8m0")
    .replace("quantize_fp8_block128_f32", "quant·blk128·f32")
    .replace("fast_accum_", "fast_accum · ");
}

function median(nums: number[]): number {
  if (nums.length === 0) return 0;
  const s = [...nums].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function parseHash(): { view: ViewId; theme: "light" | "dark" | null } {
  if (typeof window === "undefined") return { view: "matrix", theme: null };
  const parts = window.location.hash.replace(/^#/, "").toLowerCase().split(",").filter(Boolean);
  let view: ViewId = "matrix";
  let theme: "light" | "dark" | null = null;
  for (const p of parts) {
    if (p === "matrix" || p === "roofline" || p === "scaling" || p === "coverage") view = p;
    if (p === "dark" || p === "light") theme = p;
  }
  return { view, theme };
}

export default function OpsPerfExplorer() {
  const init = useMemo(() => parseHash(), []);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    if (init.theme) return init.theme;
    if (typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)").matches) return "dark";
    return "light";
  });
  const [view, setView] = useState<ViewId>(init.view);
  const [family, setFamily] = useState<string>("all");
  const [query, setQuery] = useState("");
  const [metric, setMetric] = useState<MetricMode>("throughput_sol");
  const [selectedCase, setSelectedCase] = useState<string | null>(DATA.cases[0]?.case_id ?? null);
  const [roofDev, setRoofDev] = useState<string>(DATA.devices[DATA.devices.length - 1]?.id ?? "");
  const [cmpDev, setCmpDev] = useState<string>(DATA.devices.length > 1 ? DATA.devices[DATA.devices.length - 2].id : "none");
  const [activePt, setActivePt] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const filteredCases = useMemo(() => {
    const q = query.trim().toLowerCase();
    return DATA.cases.filter((r) => {
      if (family !== "all" && r.family !== family) return false;
      if (!q) return true;
      return (
        r.op.toLowerCase().includes(q) ||
        r.case_id.toLowerCase().includes(q) ||
        r.shape.toLowerCase().includes(q) ||
        r.variant.toLowerCase().includes(q)
      );
    });
  }, [family, query]);

  const scalingGroups = useMemo(() => {
    const m = new Map<string, CaseRow[]>();
    for (const c of DATA.cases) {
      if (!c.dynamic_group) continue;
      const list = m.get(c.dynamic_group) ?? [];
      list.push(c);
      m.set(c.dynamic_group, list);
    }
    return [...m.entries()]
      .filter(([, arr]) => arr.length >= 2)
      .map(([name, arr]) => [name, [...arr].sort((a, b) => a.dynamic_extent - b.dynamic_extent)] as const);
  }, []);

  const zeroBench = DATA.coverage.filter((c) => c.benchmarks === 0).length;
  const totalTests = DATA.coverage.reduce((s, c) => s + c.tests, 0);
  const spec = DATA.devices.find((d) => d.id === roofDev) ?? DATA.devices[0];
  const cmp = cmpDev === "none" ? null : DATA.devices.find((d) => d.id === cmpDev && d.id !== spec?.id) ?? null;

  return (
    <div className="app">
      <header className="masthead">
        <div className="masthead-inner">
          <span className="brand">[zigfa]</span>
          <span className="masthead-title">Operator Performance Across Tested GPUs</span>
          <div className="masthead-meta">
            <span>
              {DATA.devices.length} GPUs · {DATA.coverage.length} ops · {DATA.cases.length} shapes · {totalTests} verify tests
            </span>
            <button className="theme-btn" onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}>
              {theme === "light" ? "Dark" : "Light"}
            </button>
          </div>
        </div>
      </header>

      <main className="workspace">
        <div className="toolbar">
          <nav className="tabs">
            <button className={`tab${view === "matrix" ? " active" : ""}`} onClick={() => setView("matrix")}>Matrix</button>
            <button className={`tab${view === "roofline" ? " active" : ""}`} onClick={() => setView("roofline")}>Roofline</button>
            <button className={`tab${view === "scaling" ? " active" : ""}`} onClick={() => setView("scaling")}>Shape Scaling</button>
            <button className={`tab${view === "coverage" ? " active" : ""}`} onClick={() => setView("coverage")}>
              Coverage {zeroBench > 0 ? `(${zeroBench} gaps)` : "(20/20)"}
            </button>
          </nav>

          {view === "matrix" && (
            <div className="controls">
              <div className="seg">
                <button className={metric === "throughput_sol" ? "active" : ""} onClick={() => setMetric("throughput_sol")}>Throughput + SoL</button>
                <button className={metric === "latency" ? "active" : ""} onClick={() => setMetric("latency")}>Latency (us)</button>
                <button className={metric === "sol_only" ? "active" : ""} onClick={() => setMetric("sol_only")}>% SoL bar</button>
              </div>
              <input
                className="filter-input"
                type="search"
                placeholder="Filter op or shape..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
          )}
        </div>

        {view === "matrix" && (
          <>
            <div className="subbar">
              <div className="fam-tabs">
                <button className={`fam-btn${family === "all" ? " active" : ""}`} onClick={() => setFamily("all")}>
                  All ({DATA.cases.length})
                </button>
                {FAM_ORDER.map((f) => {
                  const n = DATA.cases.filter((c) => c.family === f).length;
                  if (n === 0) return null;
                  return (
                    <button key={f} className={`fam-btn${family === f ? " active" : ""}`} onClick={() => setFamily(f)}>
                      {FAM_SHORT[f]} ({n})
                    </button>
                  );
                })}
              </div>
              <div className="legend-inline">
                <span><span className="dot" style={{ background: "var(--tone-1)" }} />≥65% Spec SoL</span>
                <span><span className="dot" style={{ background: "var(--tone-3)" }} />40–64%</span>
                <span><span className="dot" style={{ background: "var(--tone-2)" }} />&lt;40%</span>
                <span>Click row for detail</span>
              </div>
            </div>

            <div className="table-wrap">
              <table className="matrix">
                <thead>
                  <tr>
                    <th style={{ minWidth: 180 }}>Operation &amp; variant</th>
                    <th style={{ minWidth: 108 }}>Shape</th>
                    <th className="num" style={{ minWidth: 42 }}>AI</th>
                    {DATA.devices.map((d) => (
                      <th key={d.id} className="num perf-cell">
                        <span className="dev-th-name">{d.short}</span>
                        <span className="dev-th-meta">
                          {d.arch} · {d.bw >= 1000 ? `${(d.bw / 1000).toFixed(1)}T` : `${d.bw.toFixed(0)}G`}/
                          {d.fp8 > 0 ? (d.fp8 >= 1000 ? `${(d.fp8 / 1000).toFixed(1)}P` : `${d.fp8.toFixed(0)}T`) : `${d.bf16.toFixed(0)}T`}
                        </span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {FAM_ORDER.map((f) => {
                    const items = filteredCases.filter((r) => r.family === f);
                    if (items.length === 0) return null;
                    return (
                      <React.Fragment key={f}>
                        <tr className="fam-sep">
                          <td colSpan={3 + DATA.devices.length}>
                            {FAM_LABELS[f]}
                            <span className="fam-count">{items.length} shapes</span>
                          </td>
                        </tr>
                        {items.map((r) => {
                          const open = selectedCase === r.case_id;
                          return (
                            <React.Fragment key={r.case_id}>
                              <tr
                                className={`data-row${open ? " selected" : ""}`}
                                onClick={() => setSelectedCase(open ? null : r.case_id)}
                              >
                                <td>
                                  <span className="op-name">{r.op}</span>
                                  <span className="op-variant" title={r.case_id}>{cleanVariant(r)}</span>
                                </td>
                                <td className="shape-cell">{r.shape}</td>
                                <td className="num ai-cell">{r.ai >= 10 ? r.ai.toFixed(0) : r.ai.toFixed(1)}</td>
                                {DATA.devices.map((d) => {
                                  const c = r.results[d.id];
                                  if (!c) {
                                    return (
                                      <td key={d.id} className="cell-empty">
                                        {d.mxfp8 === 0 && r.compute_unit === "mxfp8_tensor_core" ? "n/a" : "—"}
                                      </td>
                                    );
                                  }
                                  const p = fmtPrimary(c);
                                  const w = Math.min(100, Math.max(2, c.pct_sol));
                                  return (
                                    <td key={d.id} className="num perf-cell">
                                      {metric === "throughput_sol" && (
                                        <>
                                          <div className="perf-top">
                                            <span className="perf-primary">{p.val}</span>
                                            <span className="perf-unit">{p.unit}</span>
                                          </div>
                                          <div className="perf-sub">
                                            <span className="src-mark">{c.regime === "mem_bw" ? "BW" : "TC"}</span>
                                            <div className="sol-track">
                                              <div className="sol-fill" style={{ width: `${w}%`, background: solFill(c.pct_sol) }} />
                                            </div>
                                            <span className="sol-pct">{c.pct_sol.toFixed(0)}%</span>
                                          </div>
                                        </>
                                      )}
                                      {metric === "latency" && (
                                        <>
                                          <div className="perf-top"><span className="perf-primary">{fmtUs(c.us)}</span></div>
                                          <div className="perf-sub">
                                            <span className="src-mark">SoL {fmtUs(c.t_sol_us)}</span>
                                            <span className="sol-pct">{c.pct_sol.toFixed(0)}%</span>
                                          </div>
                                        </>
                                      )}
                                      {metric === "sol_only" && (
                                        <>
                                          <div className="perf-top">
                                            <span className="perf-primary">{c.pct_sol.toFixed(1)}%</span>
                                            <span className="perf-unit">{c.regime === "mem_bw" ? "BW" : "TC"}</span>
                                          </div>
                                          <div className="perf-sub">
                                            <div className="sol-track" style={{ width: 92 }}>
                                              <div className="sol-fill" style={{ width: `${w}%`, background: solFill(c.pct_sol) }} />
                                            </div>
                                          </div>
                                        </>
                                      )}
                                    </td>
                                  );
                                })}
                              </tr>
                              {open && (
                                <tr className="detail-row">
                                  <td colSpan={3 + DATA.devices.length}>
                                    <div className="detail-head">
                                      <span className="detail-id">{r.case_id}</span>
                                      <span className="detail-stats">
                                        shape {r.shape} · {(r.bytes / 1e6).toFixed(2)} MB · {r.flops > 0 ? `${(r.flops / 1e9).toFixed(1)} GFLOP` : "0 FLOP"} · AI {r.ai} FLOP/B
                                      </span>
                                    </div>
                                    <table className="detail-tbl">
                                      <thead>
                                        <tr>
                                          <th>Device</th>
                                          <th>Arch</th>
                                          <th className="num">Median</th>
                                          <th className="num">Spec floor</th>
                                          <th className="num">TF/s</th>
                                          <th className="num">GB/s</th>
                                          <th className="num">% SoL</th>
                                          <th>Regime</th>
                                          <th className="num">Δ vs base</th>
                                          <th>Freshness</th>
                                        </tr>
                                      </thead>
                                      <tbody>
                                        {DATA.devices.map((d) => {
                                          const c = r.results[d.id];
                                          if (!c) return null;
                                          return (
                                            <tr key={d.id}>
                                              <td>{d.name}</td>
                                              <td>{d.arch}</td>
                                              <td className="num">{fmtUs(c.us)}</td>
                                              <td className="num">{fmtUs(c.t_sol_us)}</td>
                                              <td className="num">{c.tflops > 0 ? c.tflops.toFixed(2) : "—"}</td>
                                              <td className="num">{c.gbps.toFixed(1)}</td>
                                              <td className="num" style={{ fontWeight: 600 }}>{c.pct_sol.toFixed(1)}%</td>
                                              <td>{regimeLabel(c.regime)}</td>
                                              <td className="num">
                                                {c.delta === null ? (
                                                  <span style={{ color: "var(--muted)" }}>—</span>
                                                ) : (
                                                  <span className={c.delta > 0.2 ? "pos" : c.delta < -0.5 ? "neg" : ""}>
                                                    {c.delta >= 0 ? `+${c.delta.toFixed(2)}%` : `${c.delta.toFixed(2)}%`}
                                                  </span>
                                                )}
                                              </td>
                                              <td className={c.freshness === "stale" ? "neu" : ""}>
                                                {c.freshness}{c.git_rev ? ` (${c.git_rev})` : ""}
                                              </td>
                                            </tr>
                                          );
                                        })}
                                      </tbody>
                                    </table>
                                  </td>
                                </tr>
                              )}
                            </React.Fragment>
                          );
                        })}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}

        {view === "roofline" && spec && (() => {
          const pts = DATA.cases.filter((r) => r.results[spec.id] && r.flops > 0 && r.ai > 0).map((r) => ({ r, c: r.results[spec.id] }));
          const bwOnly = DATA.cases.filter((r) => r.results[spec.id] && (r.flops === 0 || r.ai === 0)).map((r) => ({ r, c: r.results[spec.id] }));
          const active = pts.find((p) => p.r.case_id === activePt) ?? [...pts].sort((a, b) => b.c.tflops - a.c.tflops)[0] ?? null;
          const W = 820, H = 430, pad = { l: 58, r: 152, t: 20, b: 48 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
          const minAI = 0.1, maxAI = 10000, minTF = 0.05;
          const maxTF = Math.max(spec.fp8 || spec.bf16, cmp ? (cmp.fp8 || cmp.bf16) : 0, 400) * 1.45;
          const xOf = (ai: number) => pad.l + ((Math.log10(Math.max(minAI, Math.min(maxAI, ai))) - Math.log10(minAI)) / (Math.log10(maxAI) - Math.log10(minAI))) * pw;
          const yOf = (tf: number) => pad.t + ph - ((Math.log10(Math.max(minTF, Math.min(maxTF, tf))) - Math.log10(minTF)) / (Math.log10(maxTF) - Math.log10(minTF))) * ph;
          const rPath = (s: DeviceSpec, ceil: number) => {
            const bw = s.bw / 1000;
            const rd = ceil / bw;
            return `M ${xOf(minAI).toFixed(1)} ${yOf(Math.min(ceil, minAI * bw)).toFixed(1)} L ${xOf(rd).toFixed(1)} ${yOf(ceil).toFixed(1)} L ${xOf(maxAI).toFixed(1)} ${yOf(ceil).toFixed(1)}`;
          };
          const rBf16 = spec.bf16 / (spec.bw / 1000);
          const rFp8 = spec.fp8 > 0 ? spec.fp8 / (spec.bw / 1000) : null;
          const rightLabels: { key: string; y: number; text: string; fill: string; size: number }[] = [];
          if (cmp) {
            const cc = cmp.fp8 > 0 ? cmp.fp8 : cmp.bf16;
            rightLabels.push({ key: "cmp", y: yOf(cc) + 3.5, text: `${cmp.short} ${cc.toFixed(0)}T`, fill: "var(--muted)", size: 10 });
          }
          if (spec.fp8 > 0) {
            rightLabels.push({ key: "fp8", y: yOf(spec.fp8) + 3.5, text: `FP8 ${spec.fp8.toFixed(0)}T (r=${rFp8!.toFixed(0)})`, fill: "var(--series-1)", size: 10 });
          }
          if (spec.meas_fp8) {
            rightLabels.push({ key: "meas", y: yOf(spec.meas_fp8) + 3.5, text: `cuBLASLt ${spec.meas_fp8.toFixed(0)}T`, fill: "var(--muted)", size: 9.5 });
          }
          rightLabels.push({ key: "bf16", y: yOf(spec.bf16) + 3.5, text: `BF16 ${spec.bf16.toFixed(0)}T (r=${rBf16.toFixed(0)})`, fill: "var(--series-3)", size: 10 });
          rightLabels.sort((a, b) => a.y - b.y);
          for (let li = 1; li < rightLabels.length; li++) {
            if (rightLabels[li].y - rightLabels[li - 1].y < 13) rightLabels[li].y = rightLabels[li - 1].y + 13;
          }
          return (
            <div>
              <div className="subbar">
                <div className="fam-tabs">
                  {DATA.devices.map((d) => (
                    <button key={d.id} className={`fam-btn${d.id === spec.id ? " active" : ""}`} onClick={() => { setRoofDev(d.id); setActivePt(null); }}>
                      {d.short} ({d.arch})
                    </button>
                  ))}
                </div>
                <label style={{ fontSize: 12, color: "var(--muted)" }}>
                  Overlay:{" "}
                  <select className="select-input" value={cmpDev} onChange={(e) => setCmpDev(e.target.value)}>
                    <option value="none">None</option>
                    {DATA.devices.filter((d) => d.id !== spec.id).map((d) => (
                      <option key={d.id} value={d.id}>{d.short} ({d.arch})</option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="roofline-grid">
                <div className="roofline-svg-wrap">
                  <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
                    {[0.1, 1, 10, 100, 1000, 10000].map((t) => (
                      <g key={`x-${t}`}>
                        <line x1={xOf(t)} y1={pad.t} x2={xOf(t)} y2={pad.t + ph} stroke="var(--grid)" />
                        <text x={xOf(t)} y={pad.t + ph + 16} textAnchor="middle" fill="var(--muted)" fontSize={11} fontFamily="var(--font-mono)">{t}</text>
                      </g>
                    ))}
                    {[0.1, 1, 10, 100, 1000, 5000].filter((t) => t <= maxTF).map((t) => (
                      <g key={`y-${t}`}>
                        <line x1={pad.l} y1={yOf(t)} x2={pad.l + pw} y2={yOf(t)} stroke="var(--grid)" />
                        <text x={pad.l - 8} y={yOf(t) + 4} textAnchor="end" fill="var(--muted)" fontSize={11} fontFamily="var(--font-mono)">{t}</text>
                      </g>
                    ))}
                    <line x1={pad.l} y1={pad.t} x2={pad.l} y2={pad.t + ph} stroke="var(--line)" />
                    <line x1={pad.l} y1={pad.t + ph} x2={pad.l + pw} y2={pad.t + ph} stroke="var(--line)" />
                    {cmp && (
                      <path d={rPath(cmp, cmp.fp8 > 0 ? cmp.fp8 : cmp.bf16)} fill="none" stroke="var(--muted)" strokeWidth={1.25} strokeDasharray="4 4" opacity={0.75} />
                    )}
                    <path d={rPath(spec, spec.bf16)} fill="none" stroke="var(--series-3)" strokeWidth={1.75} />
                    {spec.fp8 > 0 && (
                      <path d={rPath(spec, spec.fp8)} fill="none" stroke="var(--series-1)" strokeWidth={2} />
                    )}
                    {spec.meas_fp8 && (
                      <line x1={xOf(spec.meas_fp8 / (spec.bw / 1000))} y1={yOf(spec.meas_fp8)} x2={pad.l + pw} y2={yOf(spec.meas_fp8)} stroke="var(--series-1)" strokeDasharray="2 3" opacity={0.75} />
                    )}
                    {rightLabels.map((lb) => (
                      <text key={lb.key} x={pad.l + pw + 6} y={lb.y} fill={lb.fill} fontSize={lb.size} fontFamily="var(--font-mono)">
                        {lb.text}
                      </text>
                    ))}
                    <text x={xOf(0.8)} y={yOf(0.8 * (spec.bw / 1000)) - 14} fill="var(--ink)" fontSize={10.5} fontFamily="var(--font-mono)" style={{ paintOrder: "stroke", stroke: "var(--canvas)", strokeWidth: 4 }}>
                      HBM {spec.bw.toFixed(0)} GB/s
                    </text>
                    {pts.map(({ r, c }) => {
                      const cx = xOf(r.ai), cy = yOf(Math.max(minTF, c.tflops)), sel = active?.r.case_id === r.case_id, col = FAM_COLOR[r.family] ?? SERIES[0];
                      return (
                        <g key={r.case_id} style={{ cursor: "pointer" }} onClick={() => setActivePt(r.case_id)} onMouseEnter={() => setActivePt(r.case_id)}>
                          {r.family === "gemm" ? (
                            <rect x={cx - (sel ? 5.5 : 4)} y={cy - (sel ? 5.5 : 4)} width={sel ? 11 : 8} height={sel ? 11 : 8} fill={sel ? col : "var(--canvas)"} stroke={col} strokeWidth={sel ? 2.2 : 1.7} />
                          ) : r.family === "attn" ? (
                            <polygon points={`${cx},${cy - (sel ? 6 : 4.8)} ${cx + (sel ? 6 : 4.8)},${cy} ${cx},${cy + (sel ? 6 : 4.8)} ${cx - (sel ? 6 : 4.8)},${cy}`} fill={sel ? col : "var(--canvas)"} stroke={col} strokeWidth={sel ? 2.2 : 1.7} />
                          ) : (
                            <circle cx={cx} cy={cy} r={sel ? 5.2 : 3.6} fill={sel ? col : "var(--canvas)"} stroke={col} strokeWidth={sel ? 2.2 : 1.6} />
                          )}
                        </g>
                      );
                    })}
                  </svg>
                </div>

                <div className="roofline-side">
                  <div style={{ fontFamily: "var(--font-title)", fontWeight: 700, fontSize: 14 }}>{spec.name}</div>
                  <div style={{ color: "var(--muted)", fontSize: 12, marginBottom: 8 }}>{spec.arch} · {spec.sms} SMs · {spec.env}{spec.git_rev ? ` · ${spec.git_rev}` : ""}</div>
                  {active && (
                    <div style={{ borderTop: "1px solid var(--grid)", paddingTop: 10 }}>
                      <div className="op-name">{active.r.op}</div>
                      <div className="op-variant" style={{ maxWidth: "none" }}>{cleanVariant(active.r)} · {active.r.shape}</div>
                      <div className="kv-list">
                        <span className="kv-k">Median</span><span className="kv-v">{fmtUs(active.c.us)}</span>
                        <span className="kv-k">Spec floor</span><span className="kv-v">{fmtUs(active.c.t_sol_us)}</span>
                        <span className="kv-k">% Spec SoL</span><span className="kv-v" style={{ color: solFill(active.c.pct_sol), fontWeight: 700 }}>{active.c.pct_sol.toFixed(1)}%</span>
                        <span className="kv-k">Achieved TF/s</span><span className="kv-v">{active.c.tflops.toFixed(2)}</span>
                        <span className="kv-k">Achieved GB/s</span><span className="kv-v">{active.c.gbps.toFixed(1)}</span>
                        <span className="kv-k">AI</span><span className="kv-v">{active.r.ai} FLOP/B</span>
                        <span className="kv-k">Regime</span><span className="kv-v">{regimeLabel(active.c.regime)}</span>
                      </div>
                    </div>
                  )}
                  {bwOnly.length > 0 && (
                    <div style={{ borderTop: "1px solid var(--grid)", paddingTop: 8 }}>
                      <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 4 }}>Zero-FLOP BW ops (AI = 0)</div>
                      {bwOnly.slice(0, 8).map(({ r, c }) => (
                        <div key={r.case_id} style={{ display: "flex", justifyContent: "space-between", font: "11.5px var(--font-mono)", padding: "2px 0", borderBottom: "1px solid var(--grid)" }}>
                          <span>{r.op} {r.shape}</span>
                          <span>{c.gbps.toFixed(0)}G ({c.pct_sol.toFixed(0)}%)</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              <div className="section-head">
                <h2>Device spec-sheet ceilings &amp; achieved peaks</h2>
                <span className="section-sub">Evaluated against tests/sol_bench.zig known_device_specs</span>
              </div>
              <div className="table-wrap">
                <table className="matrix">
                  <thead>
                    <tr>
                      <th>Device</th><th>Arch</th><th className="num">SMs</th><th className="num">Spec BW</th><th className="num">Spec BF16</th><th className="num">Spec FP8</th><th className="num">Peak (BW / BF16 / FP8)</th><th className="num">Med / Max % SoL</th>
                    </tr>
                  </thead>
                  <tbody>
                    {DATA.devices.map((d) => {
                      const cs = DATA.cases.filter((r) => r.results[d.id]).map((r) => ({ r, c: r.results[d.id] }));
                      const pBW = Math.max(0, ...cs.filter((x) => x.c.regime === "mem_bw").map((x) => x.c.gbps));
                      const pBF = Math.max(0, ...cs.filter((x) => x.r.compute_unit === "bf16_tensor_core").map((x) => x.c.tflops));
                      const pF8 = Math.max(0, ...cs.filter((x) => x.r.compute_unit === "fp8_tensor_core" || x.r.compute_unit === "mxfp8_tensor_core").map((x) => x.c.tflops));
                      const sols = cs.map((x) => x.c.pct_sol);
                      return (
                        <tr key={d.id} className={`data-row${d.id === spec.id ? " selected" : ""}`} onClick={() => setRoofDev(d.id)}>
                          <td><span className="op-name">{d.name}</span><span className="op-variant">{d.env} · {cs.length}/{DATA.cases.length} shapes</span></td>
                          <td className="shape-cell">{d.arch}</td>
                          <td className="num shape-cell">{d.sms}</td>
                          <td className="num shape-cell">{Math.round(d.bw).toLocaleString("en-US")} GB/s</td>
                          <td className="num shape-cell">{d.bf16.toFixed(0)} TF/s</td>
                          <td className="num shape-cell">{d.fp8 > 0 ? `${d.fp8.toFixed(0)} TF/s` : "n/a"}</td>
                          <td className="num shape-cell">{pBW > 0 ? `${pBW.toFixed(0)}G` : "—"} / {pBF > 0 ? `${pBF.toFixed(0)}T` : "—"} / {pF8 > 0 ? `${pF8.toFixed(0)}T` : "—"}</td>
                          <td className="num shape-cell" style={{ fontWeight: 600 }}>{median(sols).toFixed(1)}% / {Math.max(0, ...sols).toFixed(1)}%</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          );
        })()}

        {view === "scaling" && (
          <div>
            <div className="subbar">
              <div className="legend-inline">
                {DATA.devices.map((d, idx) => (
                  <span key={d.id}><span className="dot" style={{ background: SERIES[idx % SERIES.length] }} />{d.short} ({d.arch})</span>
                ))}
              </div>
              <span style={{ fontSize: 12, color: "var(--muted)" }}>Shared Y-axis: 0–100% Spec SoL</span>
            </div>
            <div className="multiples-grid">
              {scalingGroups.map(([gname, arr]) => {
                const W = 310, H = 148, pad = { l: 34, r: 16, t: 10, b: 24 }, pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
                const xAt = (i: number) => (arr.length === 1 ? pad.l + pw / 2 : pad.l + (i / (arr.length - 1)) * pw);
                const yAt = (p: number) => pad.t + ph - (Math.min(100, Math.max(0, p)) / 100) * ph;
                return (
                  <div key={gname} className="mult-item">
                    <div className="mult-title" title={gname}>{gname}</div>
                    <div className="mult-sub">{arr[0].op} · {arr.map((x) => x.dynamic_extent).join(" → ")}</div>
                    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
                      {[0, 25, 50, 75, 100].map((v) => (
                        <g key={v}>
                          <line x1={pad.l} y1={yAt(v)} x2={pad.l + pw} y2={yAt(v)} stroke="var(--grid)" />
                          {v % 50 === 0 && <text x={pad.l - 6} y={yAt(v) + 3.5} textAnchor="end" fill="var(--muted)" fontSize={10} fontFamily="var(--font-mono)">{v}%</text>}
                        </g>
                      ))}
                      {arr.map((r, i) => (
                        <text key={r.case_id} x={xAt(i)} y={H - 6} textAnchor="middle" fill="var(--muted)" fontSize={10} fontFamily="var(--font-mono)">{r.dynamic_extent}</text>
                      ))}
                      {DATA.devices.map((d, di) => {
                        const pts = arr.map((r, i) => (r.results[d.id] ? { i, p: r.results[d.id].pct_sol } : null)).filter((x): x is { i: number; p: number } => x !== null);
                        if (pts.length === 0) return null;
                        const pathD = pts.map((pt, k) => `${k === 0 ? "M" : "L"} ${xAt(pt.i).toFixed(1)} ${yAt(pt.p).toFixed(1)}`).join(" ");
                        return (
                          <g key={d.id}>
                            <path d={pathD} fill="none" stroke={SERIES[di % SERIES.length]} strokeWidth={1.75} />
                            {pts.map((pt) => (
                              <circle key={pt.i} cx={xAt(pt.i)} cy={yAt(pt.p)} r={2.6} fill={SERIES[di % SERIES.length]}>
                                <title>{`${d.short} @ ${arr[pt.i].shape}: ${pt.p.toFixed(1)}% SoL`}</title>
                              </circle>
                            ))}
                          </g>
                        );
                      })}
                    </svg>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {view === "coverage" && (
          <div>
            <div className="subbar">
              <div>
                <strong>{DATA.coverage.length} / {DATA.coverage.length} ops have verify tests</strong> ({totalTests} total) ·{" "}
                <span className={zeroBench > 0 ? "neg" : "pos"}>{zeroBench} ops missing benchmarks</span> ({DATA.coverage.reduce((s, c) => s + c.benchmarks, 0)} benchmark shapes)
              </div>
            </div>
            <div className="table-wrap">
              <table className="matrix">
                <thead>
                  <tr><th>Registered Op (ops_table.zig)</th><th>Family</th><th className="num">Tests</th><th className="num">Benchmarks</th><th>Status</th><th>Devices measured</th></tr>
                </thead>
                <tbody>
                  {DATA.coverage.map((o) => (
                    <tr key={o.op} className="data-row" style={{ cursor: "default" }}>
                      <td className="op-name">{o.op}</td>
                      <td className="shape-cell" style={{ color: "var(--muted)" }}>{FAM_SHORT[o.family] ?? o.family}</td>
                      <td className="num shape-cell">{o.tests}</td>
                      <td className="num shape-cell" style={{ fontWeight: o.benchmarks === 0 ? 700 : 400 }}>{o.benchmarks}</td>
                      <td>
                        {o.benchmarks === 0 ? <span className="status-tag warn">no bench</span> : <span className="status-tag ok">test + bench</span>}
                      </td>
                      <td className="ai-cell">
                        {o.devices_benched.length === 0 ? "—" : o.devices_benched.map((id) => DATA.devices.find((d) => d.id === id)?.short ?? id).join(" · ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <footer className="footnote">
          <span>Generated by zig build report (tests/report_gen.zig) · % SoL evaluated against official dense NVIDIA datasheet ceilings (tests/sol_bench.zig).</span>
          <span>{DATA.cubins_checked > 0 ? `${DATA.cubins_checked} cubin hashes checked` : "cubin freshness unchecked"}</span>
        </footer>
      </main>
    </div>
  );
}
