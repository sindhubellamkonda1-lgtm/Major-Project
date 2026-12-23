import React, { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Zap,
  Thermometer,
  Clock,
  Database,
  Sparkles,
  Play,
  Pause,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  Download,
  AlertTriangle,
  LayoutDashboard,
  SlidersHorizontal,
  ChartNoAxesCombined,
  Menu,
  X,
  CircleHelp,
} from "lucide-react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ReferenceLine,
  Area,
  AreaChart,
} from "recharts";
import "./index.css";
const fmt = (v, d = 1) =>
  Number.isFinite(v)
    ? v.toLocaleString("en-IN", {
        maximumFractionDigits: d,
        minimumFractionDigits: d,
      })
    : "—";
const stamp = (t) =>
  new Date(t).toLocaleString("en-GB", {
    timeZone: "UTC",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
const short = (t) =>
  new Date(t).toLocaleString("en-GB", {
    timeZone: "UTC",
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    hour12: false,
  });
async function api(path, body, signal) {
  const r = await fetch("/api/" + path, {
    signal,
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  });
  const text = await r.text();
  let data;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    throw Error(`Request failed (${r.status}): ${text.slice(0, 160) || r.statusText}`);
  }
  if (!r.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  return data;
}
function Panel({ title, subtitle, children, extra }) {
  return (
    <section className="panel">
      <div className="panel-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {extra}
      </div>
      {children}
    </section>
  );
}
function Metric({ label, value, unit, foot, icon: Icon, tone = "blue" }) {
  return (
    <div className="metric">
      <div className="metric-top">
        <span>{label}</span>
        <span className={"metric-icon " + tone}>
          <Icon size={18} />
        </span>
      </div>
      <div className="metric-value">
        {value}
        <span>{unit}</span>
      </div>
      <div className="metric-foot">{foot}</div>
    </div>
  );
}
function Graph({ data, lines, unit, reference, yLabel }) {
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart
          data={data}
          margin={{ top: 12, right: 12, left: 0, bottom: 0 }}
        >
          <CartesianGrid
            stroke="#e5eaf0"
            strokeDasharray="3 5"
            vertical={false}
          />
          <XAxis
            dataKey="timestamp"
            tickFormatter={short}
            tick={{ fontSize: 10, fill: "#64748b" }}
            minTickGap={36}
          />
          <YAxis
            width={56}
            unit={unit}
            tick={{ fontSize: 11, fill: "#64748b" }}
          />
          <Tooltip
            labelFormatter={stamp}
            formatter={(v, n) => [fmt(v, 2) + unit, n]}
          />
          <Legend
            iconType="circle"
            wrapperStyle={{ fontSize: 12, paddingTop: 10 }}
          />
          {reference && (
            <ReferenceLine
              y={reference.value}
              stroke="#b45309"
              strokeDasharray="5 4"
              label={{
                value: reference.label,
                fill: "#b45309",
                fontSize: 11,
                position: "insideTopRight",
              }}
            />
          )}
          {lines.map((l) => (
            <Line
              key={l.key}
              dataKey={l.key}
              name={l.name}
              stroke={l.color}
              strokeWidth={2.3}
              dot={false}
              strokeDasharray={l.dash ? "5 4" : undefined}
              connectNulls={false}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
function App() {
  const [status, S] = useState(null),
    [data, D] = useState(null),
    [index, I] = useState(0),
    [hours, H] = useState(72),
    [pct, P] = useState(85),
    [offset, O] = useState(0),
    [play, PlaySet] = useState(false),
    [page, Page] = useState("Overview"),
    [metrics, M] = useState([]),
    [error, E] = useState(""),
    [busy, B] = useState(""),
    [notice, N] = useState(""),
    [question, Q] = useState(
      "Explain the next 3 hours of transformer risk in simple terms.",
    ),
    [answer, A] = useState(""),
    [saved, Save] = useState([]),
    [menu, MenuSet] = useState(false),
    [retry, Retry] = useState(0),
    [uploadResult, UploadResult] = useState(null),
    [uploadFile, UploadFile] = useState(null),
    [weatherFile, WeatherFile] = useState(null),
    [emailRecipient, EmailRecipient] = useState("");
  async function uploadHistorical() {
    if (!uploadFile) return;
    B("Uploading historical data…");
    E("");
    try {
      const form = new FormData();
      form.append("file", uploadFile);
      if (weatherFile) form.append("weather_file", weatherFile);
      const r = await fetch("/api/upload-historical", { method: "POST", body: form });
      const d = await r.json();
      if (!r.ok) throw Error(typeof d.detail === "string" ? d.detail : "Upload failed");
      UploadResult(d);
      N(d.message);
    } catch (e) {
      E(e.message);
    } finally {
      B("");
    }
  }
  async function sendOverheatEmail() {
    if (!uploadResult || !emailRecipient) return;
    B("Sending alert email…");
    try {
      const d = await api("send-overheat-email", {
        recipient: emailRecipient,
        transformer: uploadFile?.name?.replace(/\.csv$/i, "") || "Uploaded transformer",
        hotspot_c: Math.max(...uploadResult.forecasts.map((x) => x.hotspot_c)),
        timestamp: uploadResult.forecasts[0]?.timestamp || uploadResult.timestamp,
      });
      N(d.message);
    } catch (e) {
      E(e.message);
    } finally {
      B("");
    }
  }
  useEffect(() => {
    let live = true;
    api("status")
      .then((s) => {
        if (live) {
          S(s);
          I(s.test_start);
          E("");
        }
      })
      .catch((e) => live && E(e.message));
    api("evaluation")
      .then((x) => live && M(x.metrics))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [retry]);
  useEffect(() => {
    if (!status) return;
    const c = new AbortController();
    api(
      "dashboard?" +
        new URLSearchParams({ index, hours, percentile: pct, offset }),
      null,
      c.signal,
    )
      .then((d) => {
        D(d);
        E("");
      })
      .catch((e) => {
        if (e.name !== "AbortError") E(e.message);
      });
    return () => c.abort();
  }, [status, index, hours, pct, offset, retry]);
  useEffect(() => {
    if (!play || !status) return;
    const t = setInterval(
      () =>
        I((i) => {
          if (i >= status.last_index) {
            return i;
          }
          return i + 1;
        }),
      900,
    );
    return () => clearInterval(t);
  }, [play, status]);
  useEffect(() => {
    if (status && index >= status.last_index) PlaySet(false);
  }, [index, status]);
  useEffect(() => {
    if (page === "Saved snapshots")
      api("snapshots")
        .then((x) => Save(x.items))
        .catch((e) => E(e.message));
  }, [page, notice]);
  const request = { index, percentile: pct, offset };
  const stale =
    data &&
    (data.index !== index ||
      data.percentile !== pct ||
      data.ambient_offset_c !== offset);
  async function action(type) {
    PlaySet(false);
    B(type);
    E("");
    N("");
    try {
      if (type === "assistant") {
        const r = await api("assistant", { ...request, question });
        A(r.answer);
      } else if (type === "retrain") {
        const r = await api("retrain", request);
        N(
          r.message +
            (r.observed_pre_update_metrics
              ? " Prior 1-hour RMSE: " +
                fmt(r.observed_pre_update_metrics.rmse, 2) +
                " kWh."
              : ""),
        );
        const updated = await api(
          "dashboard?" +
            new URLSearchParams({ index, hours, percentile: pct, offset }),
        );
        D(updated);
      } else {
        const r = await api("snapshots", request);
        N(r.message);
      }
    } catch (e) {
      E(e.message);
    } finally {
      B("");
    }
  }
  function evalCsv() {
    if (!metrics.length) return;
    const keys = Object.keys(metrics[0]);
    const url = URL.createObjectURL(
      new Blob(
        [
          [
            keys.join(","),
            ...metrics.map((m) => keys.map((k) => m[k]).join(",")),
          ].join("\n"),
        ],
        { type: "text/csv" },
      ),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "fixed_holdout_metrics.csv";
    a.click();
    URL.revokeObjectURL(url);
  }
  function csv() {
    if (!data) return;
    const keys = [
      "timestamp",
      "load_kw",
      "ambient_c",
      "top_oil_c",
      "hotspot_c",
      "faa",
      "loss_pct",
    ];
    const text = [
      keys.join(","),
      ...data.history.map((x) => keys.map((k) => x[k]).join(",")),
    ].join("\n");
    const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "transformer_history.csv";
    a.click();
    URL.revokeObjectURL(url);
  }
  const nav = [
    ["Overview", LayoutDashboard],
    ["Data & alerts", Database],
    ["Model evaluation", ChartNoAxesCombined],
    ["Simulation settings", SlidersHorizontal],
    ["Saved snapshots", Database],
    ["Gemini assistant", Sparkles],
  ];
  const curr = data?.current;
  const graphData = data
    ? [
        ...data.history
          .slice(0, -1)
          .map((x) => ({ ...x, forecast_kw: null, forecast_hotspot: null })),
        {
          ...data.history.at(-1),
          forecast_kw: curr.load_kw,
          forecast_hotspot: curr.hotspot_c,
        },
        ...data.forecasts.map((x) => ({
          timestamp: x.timestamp,
          forecast_kw: x.load_kw,
          forecast_hotspot: x.hotspot_c,
        })),
      ]
    : [];
  return (
    <div className="shell">
      <aside className={"sidebar " + (menu ? "open" : "")}>
        <div className="brand">
          <div className="brand-mark">
            <Zap size={25} fill="#5eead4" />
          </div>
          <div>
            <b>GridSense</b>
            <span>TRANSFORMER LAB</span>
          </div>
          <button
            className="mobile icon-only close"
            onClick={() => MenuSet(false)}
            aria-label="Close menu"
          >
            <X />
          </button>
        </div>
        <div className="workspace">
          <div className="tiny">PROJECT WORKSPACE</div>
          <strong>Batch 11A</strong>
          <span>GNITS · EEE</span>
        </div>
        <nav>
          {nav.map(([p, Icon]) => (
            <button
              key={p}
              className={page === p ? "active" : ""}
              onClick={() => {
                Page(p);
                MenuSet(false);
              }}
            >
              <Icon size={18} />
              {p}
            </button>
          ))}
        </nav>
        <div className="side-bottom">
          <div className="side-status">
            <i className={status ? "green" : ""} />
            {status ? "API connected" : "API not connected"}
          </div>
          <div className="side-status">
            <i className={status?.mongo === "Connected" ? "green" : ""} />
            {status?.mongo === "Connected"
              ? "MongoDB connected"
              : "MongoDB offline / optional"}
          </div>
          <div className="side-status">
            <i className={status?.gemini_configured ? "green" : ""} />
            {status?.gemini_configured
              ? "Gemini key configured"
              : "Gemini not configured"}
          </div>
          <p>
            Research prototype
            <br />
            Historical replay · GMT
          </p>
        </div>
      </aside>
      <main>
        <header>
          <div className="heading">
            <button
              className="mobile icon-only"
              onClick={() => MenuSet(true)}
              aria-label="Open menu"
            >
              <Menu />
            </button>
            <div>
              <div className="breadcrumb">Transformer monitoring / {page}</div>
              <h1>
                {page === "Overview" ? "Transformer health overview" : page}
              </h1>
            </div>
          </div>
          <div className="header-tag">
            <Clock size={15} /> Historical simulation
          </div>
        </header>
        {error && (
          <div className="message error">
            <AlertTriangle size={17} />
            {error}
            <button
              onClick={() => {
                E("");
                Retry((x) => x + 1);
              }}
            >
              Retry
            </button>
          </div>
        )}
        {notice && <div className="message success">{notice}</div>}
        {!data ? (
          <div className="panel loading">
            <Activity size={30} />
            <h2>
              {error ? "Backend unavailable" : "Preparing transformer models…"}
            </h2>
            <p>
              Start FastAPI on port 8000. The first model training can take a
              minute.
            </p>
          </div>
        ) : (
          <>
            <div className="replay">
              <div>
                <div className="tiny">REPLAY TIME (UTC)</div>
                <strong>{stamp(data.timestamp)}</strong>
                {stale && <span className="small"> Updating…</span>}
              </div>
              <div className="replay-controls">
                <button
                  className="icon-only"
                  disabled={index <= status.test_start || !!busy}
                  onClick={() => I((i) => i - 1)}
                  aria-label="Previous hour"
                >
                  <ChevronLeft />
                </button>
                <button
                  className="primary"
                  disabled={!!busy || index === status.last_index}
                  onClick={() => PlaySet((x) => !x)}
                >
                  {play ? <Pause size={16} /> : <Play size={16} />}{" "}
                  {play ? "Pause" : "Replay"}
                </button>
                <button
                  className="icon-only"
                  disabled={index >= status.last_index || !!busy}
                  onClick={() => I((i) => i + 1)}
                  aria-label="Next hour"
                >
                  <ChevronRight />
                </button>
                <input
                  aria-label="Replay hour"
                  type="range"
                  min={status.test_start}
                  max={status.last_index}
                  value={index}
                  disabled={!!busy}
                  onChange={(e) => {
                    PlaySet(false);
                    I(+e.target.value);
                  }}
                />
                <span className="small">
                  {index - status.test_start + 1}/
                  {status.last_index - status.test_start + 1}
                </span>
              </div>
            </div>
            {page === "Data & alerts" && (
              <div className="settings-grid">
                <Panel
                  title="Upload historical transformer data"
                  subtitle="Load CSV: date_time and load_kwh. Weather for the uploaded date range is fetched automatically for Telangana."
                >
                  <div className="settings-row">
                    <input
                      type="file"
                      accept=".csv,text/csv"
                      onChange={(e) => UploadFile(e.target.files?.[0] || null)}
                    />
                    <input
                      type="file"
                      accept=".csv,text/csv"
                      title="Optional weather CSV (date_time, temperature, humidity)"
                      onChange={(e) => WeatherFile(e.target.files?.[0] || null)}
                    />
                    <button className="primary" disabled={!uploadFile || !!busy} onClick={uploadHistorical}>
                      {busy || "Run uploaded analysis"}
                    </button>
                  </div>
                  {uploadResult && (
                    <div className="settings-row" style={{ marginTop: 18 }}>
                      <div>
                        <b>{uploadResult.filename}</b>
                        <p>{uploadResult.records} records · rating {fmt(uploadResult.rating_kw, 0)} kW · current hot-spot {fmt(uploadResult.current_hotspot_c)}°C</p>
                      </div>
                      <span className={uploadResult.overheated ? "tag red" : "tag"}>
                        {uploadResult.overheated ? "Overheat predicted" : "No 110°C forecast"}
                      </span>
                    </div>
                  )}
                  {uploadResult?.forecasts && (
                    <div className="table-wrap">
                      <table>
                        <thead><tr><th>Horizon</th><th>Load kW</th><th>Hot-spot °C</th><th>Overload score</th></tr></thead>
                        <tbody>{uploadResult.forecasts.map((x) => (
                          <tr key={x.horizon}><td>{x.horizon}h</td><td>{fmt(x.load_kw, 1)}</td><td>{fmt(x.hotspot_c, 1)}</td><td>{fmt(x.overload_probability * 100, 1)}%</td></tr>
                        ))}</tbody>
                      </table>
                    </div>
                  )}
                </Panel>
                <Panel title="Overheat email alert" subtitle="Configure SMTP in backend environment variables">
                  <div className="settings-row">
                    <input
                      type="email"
                      placeholder="recipient@example.com"
                      value={emailRecipient}
                      onChange={(e) => EmailRecipient(e.target.value)}
                      disabled={!uploadResult?.overheated}
                    />
                    <button
                      className="primary"
                      disabled={!uploadResult?.overheated || !emailRecipient || !!busy}
                      onClick={sendOverheatEmail}
                    >
                      Send alert
                    </button>
                  </div>
                  {!uploadResult?.overheated && <p className="small">Email becomes available when an uploaded forecast predicts overheating.</p>}
                </Panel>
              </div>
            )}
            {page === "Overview" && (
              <>
                <div className="metrics">
                  <Metric
                    label="Observed hourly load"
                    value={fmt(curr.load_kw, 0)}
                    unit="kW"
                    foot={fmt(curr.loading_pct) + "% of scenario rating"}
                    icon={Zap}
                  />
                  <Metric
                    label="Winding hot-spot"
                    value={fmt(curr.hotspot_c)}
                    unit="°C"
                    foot="Simulated · 110°C ageing reference"
                    icon={Thermometer}
                    tone={curr.hotspot_c >= 110 ? "red" : "orange"}
                  />
                  <Metric
                    label="Top-oil temperature"
                    value={fmt(curr.top_oil_c)}
                    unit="°C"
                    foot={"Ambient " + fmt(curr.ambient_c) + "°C"}
                    icon={Activity}
                    tone="teal"
                  />
                  <Metric
                    label="Insulation loss of life"
                    value={fmt(curr.loss_pct, 5)}
                    unit="%"
                    foot="Cumulative since record start"
                    icon={Clock}
                    tone="purple"
                  />
                </div>
                <div className="two">
                  <Panel
                    title="Load forecast"
                    subtitle="Historical average power and next three hours"
                    extra={
                      <div className="seg">
                        {[24, 72, 168].map((n) => (
                          <button
                            className={hours === n ? "selected" : ""}
                            key={n}
                            onClick={() => H(n)}
                          >
                            {n}h
                          </button>
                        ))}
                      </div>
                    }
                  >
                    <Graph
                      data={graphData}
                      unit=" kW"
                      reference={{
                        value: data.rating_kw,
                        label: "Assumed rating",
                      }}
                      lines={[
                        {
                          key: "load_kw",
                          name: "Observed load",
                          color: "#1677c0",
                        },
                        {
                          key: "forecast_kw",
                          name: "Forecast",
                          color: "#0d9488",
                          dash: true,
                        },
                      ]}
                    />
                  </Panel>
                  <Panel
                    title="Thermal stress"
                    subtitle="Calculated temperatures, not sensor measurements"
                  >
                    <Graph
                      data={graphData}
                      unit="°C"
                      reference={{ value: 110, label: "Ageing reference" }}
                      lines={[
                        {
                          key: "hotspot_c",
                          name: "Hot-spot",
                          color: "#dc7725",
                        },
                        { key: "top_oil_c", name: "Top-oil", color: "#1677c0" },
                        { key: "ambient_c", name: "Ambient", color: "#8195ab" },
                        {
                          key: "forecast_hotspot",
                          name: "Forecast hot-spot",
                          color: "#b91c1c",
                          dash: true,
                        },
                      ]}
                    />
                  </Panel>
                </div>
                <div className="two lower">
                  <Panel
                    title="Next 3 hours"
                    subtitle={
                      "Classifier uses fixed " +
                      fmt(data.reference_rating_kw, 0) +
                      " kW reference rating"
                    }
                  >
                    <div className="forecast-grid">
                      {data.forecasts.map((f) => (
                        <div className="forecast" key={f.horizon}>
                          <span className="tiny">+{f.horizon} HOUR</span>
                          <strong>
                            {fmt(f.load_kw, 0)} <small>kW</small>
                          </strong>
                          <span>{fmt(f.hotspot_c)}°C hot-spot</span>
                          <div className="prob">
                            <span>Overload score</span>
                            <b>{fmt(f.overload_probability * 100, 0)}%</b>
                          </div>
                          <div className="bar">
                            <div
                              style={{
                                width: f.overload_probability * 100 + "%",
                                background:
                                  f.overload_probability >= 0.5
                                    ? "#d97706"
                                    : "#0d9488",
                              }}
                            />
                          </div>
                          <span
                            className={
                              f.scenario_overload ? "pill warn" : "pill ok"
                            }
                          >
                            {f.scenario_overload
                              ? "Scenario overload"
                              : "Below scenario rating"}
                          </span>
                          <small>
                            {f.model} · {f.classifier}
                          </small>
                        </div>
                      ))}
                    </div>
                    <p className="note">
                      Classifier scores are uncalibrated; scenario rating
                      changes the threshold-based load warning only.
                    </p>
                  </Panel>
                  <Panel
                    title="Early warnings"
                    subtitle="Model-based alerts for review"
                    extra={
                      <span
                        className={
                          "pill " + (data.alerts.length ? "warn" : "ok")
                        }
                      >
                        {data.alerts.length} active
                      </span>
                    }
                  >
                    {data.alerts.length ? (
                      data.alerts.map((a, i) => (
                        <div className={"alert " + a.level} key={i}>
                          <AlertTriangle size={17} />
                          <span>{a.text}</span>
                        </div>
                      ))
                    ) : (
                      <div className="quiet">
                        <Activity size={24} />
                        <b>No threshold alerts in current forecast</b>
                        <p>This does not establish physical safety.</p>
                      </div>
                    )}
                    <button
                      className="secondary"
                      disabled={!!busy || stale || status.mongo !== "Connected"}
                      onClick={() => action("save")}
                    >
                      <Database size={16} />{" "}
                      {busy === "save" ? "Saving…" : "Save snapshot"}
                    </button>{" "}
                    <button
                      className="secondary"
                      disabled={stale}
                      onClick={csv}
                    >
                      <Download size={16} /> CSV
                    </button>
                  </Panel>
                </div>
              </>
            )}
            {page === "Model evaluation" && (
              <Panel
                title="Fixed holdout benchmark"
                subtitle="Baseline trained on first 70% only; test starts at 85%. Independent of replay retraining."
              >
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        {[
                          "Horizon",
                          "Forecast model",
                          "RMSE",
                          "MAE",
                          "MAPE",
                          "Persistence RMSE",
                          "Hot-spot MAE (°C)",
                          "Classifier",
                          "Precision",
                          "Recall",
                          "F1",
                          "FAR",
                          "Samples",
                        ].map((h) => (
                          <th key={h}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {metrics.map((m) => (
                        <tr key={m.horizon}>
                          <td>{m.horizon}h</td>
                          <td>{m.regressor}</td>
                          <td>{fmt(m.rmse, 2)}</td>
                          <td>{fmt(m.mae, 2)}</td>
                          <td>{fmt(m.mape, 2)}%</td>
                          <td>{fmt(m.persistence_rmse, 2)}</td>
                          <td>{fmt(m.hotspot_mae_c, 2)}</td>
                          <td>{m.classifier}</td>
                          <td>{fmt(m.precision, 3)}</td>
                          <td>{fmt(m.recall, 3)}</td>
                          <td>{fmt(m.f1, 3)}</td>
                          <td>{fmt(m.far, 3)}</td>
                          <td>{m.samples}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <button
                  className="secondary"
                  disabled={!metrics.length}
                  onClick={evalCsv}
                >
                  <Download size={16} /> Export evaluation CSV
                </button>
                <p className="note">
                  Load errors are kWh per hourly interval, numerically equal to
                  hourly average kW. These are freshly computed results, not
                  copied Phase-1 metrics.
                </p>
                <div className="notice-box">
                  <b>Active models</b>
                  <p>
                    {status.lstm_available
                      ? "Train-only-scaled LSTM for 1h."
                      : "Gradient boosting used until a corrected LSTM is trained."}{" "}
                    Direct gradient boosting 2–3h, and XGBoost if installed
                    (Random Forest fallback). Found {status.features} input
                    features.
                  </p>
                </div>
                <button
                  className="primary"
                  disabled={!!busy || stale}
                  onClick={() => action("retrain")}
                >
                  <RefreshCw size={16} />{" "}
                  {busy === "retrain"
                    ? "Retraining…"
                    : "Retrain on observed data through replay hour"}
                </button>
                <p className="note">
                  Adapted model is session-only; baseline holdout results remain
                  fixed. Rewinding before adaptation uses the baseline.
                </p>
              </Panel>
            )}
            {page === "Simulation settings" && (
              <Panel
                title="Rating and weather sensitivity"
                subtitle="What-if thermal assessment; does not modify the trained classifier."
              >
                <div className="settings">
                  <label>
                    Assumed rating percentile{" "}
                    <strong>
                      {pct}th · {fmt(data.rating_kw, 0)} kW
                    </strong>
                    <input
                      type="range"
                      min="60"
                      max="95"
                      step="5"
                      value={pct}
                      onChange={(e) => {
                        PlaySet(false);
                        P(+e.target.value);
                      }}
                    />
                    <span>60th percentile — 95th percentile</span>
                  </label>
                  <label>
                    Ambient temperature offset{" "}
                    <strong>
                      {offset >= 0 ? "+" : ""}
                      {offset}°C
                    </strong>
                    <input
                      type="range"
                      min="-10"
                      max="25"
                      value={offset}
                      onChange={(e) => {
                        PlaySet(false);
                        O(+e.target.value);
                      }}
                    />
                    <span>
                      Historical ambient + offset; forecast uses last observed
                      ambient.
                    </span>
                  </label>
                </div>
                <button
                  className="secondary"
                  onClick={() => {
                    P(85);
                    O(0);
                  }}
                >
                  Reset to Phase-1 assumptions
                </button>
                <div className="notice-box">
                  <b>Parameters</b>
                  <p>
                    R = 5 · ΔTO rated = 55°C · ΔH rated = 25°C · oil τ = 180 min
                    · winding τ = 7 min · n = m = 0.8 · normal life = 180,000 h
                  </p>
                  <p>{data.limitations}</p>
                </div>
              </Panel>
            )}
            {page === "Saved snapshots" && (
              <Panel
                title="MongoDB history"
                subtitle="Stored model snapshots; latest 30"
              >
                <button
                  className="primary"
                  disabled={!!busy || stale || status.mongo !== "Connected"}
                  onClick={() => action("save")}
                >
                  <Database size={17} /> Save current snapshot
                </button>
                {status.mongo !== "Connected" && (
                  <p className="note">
                    Set MONGO_URI in backend .env and restart API to enable.
                  </p>
                )}
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        {[
                          "Replay time UTC",
                          "Rating kW",
                          "Load kW",
                          "Hot-spot °C",
                          "Warnings",
                          "Saved at UTC",
                        ].map((s) => (
                          <th key={s}>{s}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {saved.map((s, i) => (
                        <tr key={i}>
                          <td>{stamp(s.timestamp)}</td>
                          <td>{fmt(s.rating_kw, 0)}</td>
                          <td>{fmt(s.current.load_kw, 0)}</td>
                          <td>{fmt(s.current.hotspot_c)}</td>
                          <td>{s.alerts.length}</td>
                          <td>{stamp(s.saved_at)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {!saved.length && <p className="note">No saved snapshots.</p>}
                </div>
              </Panel>
            )}
            {page === "Gemini assistant" && (
              <Panel
                title="Ask about transformer risk"
                subtitle="Gemini receives the selected simulation's numerical summary, not API credentials."
              >
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    action("assistant");
                  }}
                >
                  <label htmlFor="question">Question</label>
                  <textarea
                    id="question"
                    maxLength={1000}
                    value={question}
                    onChange={(e) => Q(e.target.value)}
                    rows={4}
                  />
                  <button
                    className="primary"
                    disabled={
                      !question.trim() ||
                      !!busy ||
                      stale ||
                      !status.gemini_configured
                    }
                  >
                    <Sparkles size={16} />
                    {busy === "assistant"
                      ? "Analyzing…"
                      : "Explain current situation"}
                  </button>
                </form>
                {!status.gemini_configured && (
                  <p className="note">
                    Configure a Gemini API key in the backend .env to enable.
                  </p>
                )}
                {answer && <div className="assistant-answer">{answer}</div>}
                <p className="note">
                  AI explanations are informational, not operational
                  instructions.
                </p>
              </Panel>
            )}
            <footer>
              <CircleHelp size={15} /> Research prototype · 2013–2014 archive ·
              Assumed rating and thermal parameters · Not a live protection
              system.
            </footer>
          </>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
