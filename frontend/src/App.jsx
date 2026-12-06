import React, { useEffect, useRef, useState, useCallback } from 'react';
import Chart from 'chart.js/auto';
import {
  Activity,
  Cpu,
  Database,
  Download,
  Eye,
  EyeOff,
  Gauge,
  Layers,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Server,
  Sparkles,
  StepForward,
  Trash2,
  Upload,
  Zap,
} from 'lucide-react';

function loadColor(val) {
  if (val >= 80) return '#ef4444';
  if (val >= 60) return '#f59e0b';
  return '#10b981';
}

function MetricChart({ title, tag, history, series }) {
  const canvasRef = useRef(null);
  const chartRef = useRef(null);

  useEffect(() => {
    const ctx = canvasRef.current.getContext('2d');
    chartRef.current = new Chart(ctx, {
      type: 'line',
      data: {
        labels: [],
        datasets: series.map((s) => ({
          label: s.label,
          data: [],
          borderColor: s.color,
          backgroundColor: s.fill,
          borderWidth: 2,
          pointRadius: 2,
          fill: true,
          tension: 0.32,
        })),
      },
      options: {
        animation: false,
        responsive: true,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: {
            ticks: { color: '#94a3b8', font: { size: 11 } },
            grid: { color: 'rgba(255,255,255,0.05)' },
          },
          y: {
            ticks: { color: '#94a3b8', font: { size: 11 } },
            grid: { color: 'rgba(255,255,255,0.05)' },
          },
        },
        plugins: {
          legend: {
            labels: { color: '#f8fafc', boxWidth: 12, font: { size: 12 } },
          },
        },
      },
    });
    return () => chartRef.current?.destroy();
  }, []);

  useEffect(() => {
    if (!chartRef.current) return;
    chartRef.current.data.labels = history.map((h) => `T${h.tick}`);
    series.forEach((s, idx) => {
      chartRef.current.data.datasets[idx].data = history.map((h) => h[s.key]);
    });
    chartRef.current.update();
  }, [history, series]);

  return (
    <div className="panel">
      <div className="panel-header">
        <div className="panel-title">
          <Activity size={16} className="pink" />
          <h2>{title}</h2>
        </div>
        <span className="panel-tag">{tag}</span>
      </div>
      <canvas ref={canvasRef} height="150" />
    </div>
  );
}

function ServerPool({ title, tag, accentClass, servers, showPredicted }) {
  return (
    <div className="panel">
      <div className="panel-header">
        <div className="panel-title">
          <Server size={16} className={accentClass} />
          <h2 className={accentClass}>{title}</h2>
        </div>
        <span className="panel-tag">{tag}</span>
      </div>
      {servers.map((s) => (
        <div className="server-card" key={s.id}>
          <div className="server-head">
            <span>
              {s.name}
              <span className="server-id">{s.id}</span>
            </span>
            <span className="badge">
              {s.status} · {s.requests} reqs
            </span>
          </div>
          <div className="bars">
            <div>
              <div className="bar-label">
                <span>CPU</span>
                <span>{s.cpu}%</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{ width: `${s.cpu}%`, background: loadColor(s.cpu) }}
                />
              </div>
            </div>
            <div>
              <div className="bar-label">
                <span>Memory</span>
                <span>{s.memory}%</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{ width: `${s.memory}%`, background: loadColor(s.memory) }}
                />
              </div>
            </div>
          </div>
          <div className="metrics-row">
            <span>
              Active: <strong>{s.active_requests}</strong>
            </span>
            <span>
              Response: <strong>{s.response_time} ms</strong>
            </span>
            {showPredicted && (
              <span>
                Predicted Load: <strong className="pink">{s.predicted_load}</strong>
              </span>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [sim, setSim] = useState({
    ml_servers: [],
    rr_servers: [],
    total_requests: 0,
    ml_avg_response: 0,
    rr_avg_response: 0,
    ml_avg_cpu: 0,
    rr_avg_cpu: 0,
    history: [],
    tick: 0,
    model_metrics: {},
  });
  const [running, setRunning] = useState(false);
  const [speedMs, setSpeedMs] = useState(900);

  const [showDataset, setShowDataset] = useState(false);
  const [showTable, setShowTable] = useState(false);
  const [dataset, setDataset] = useState(null);
  const [datasetError, setDatasetError] = useState('');
  const [datasetStatus, setDatasetStatus] = useState({ text: '', isError: false });
  const [offset, setOffset] = useState(0);
  const limit = 25;

  const fileInputRef = useRef(null);
  const datasetRef = useRef(null);

  const fetchState = useCallback(async () => {
    const res = await fetch('/api/state');
    if (res.ok) setSim(await res.json());
  }, []);

  const step = useCallback(async () => {
    const res = await fetch('/api/step', { method: 'POST' });
    if (res.ok) setSim(await res.json());
  }, []);

  const reset = async () => {
    setRunning(false);
    const res = await fetch('/api/reset', { method: 'POST' });
    if (res.ok) setSim(await res.json());
  };

  useEffect(() => {
    fetchState();
  }, [fetchState]);

  useEffect(() => {
    if (!running) return undefined;
    step();
    const id = setInterval(step, speedMs);
    return () => clearInterval(id);
  }, [running, speedMs, step]);

  const loadDataset = useCallback(async (nextOffset = 0) => {
    const res = await fetch(`/api/dataset?offset=${nextOffset}&limit=${limit}`);
    const data = await res.json();
    if (!res.ok) {
      setDataset(null);
      setDatasetError(data.error || 'No dataset loaded.');
      setShowTable(false);
      setOffset(0);
      return;
    }
    setDatasetError('');
    setDataset(data);
    setOffset(data.offset);
  }, []);

  const toggleDatasetSection = () => {
    const next = !showDataset;
    setShowDataset(next);
    if (next) {
      loadDataset(0);
      setTimeout(() => {
        datasetRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
    }
  };

  const handleUpload = async () => {
    const file = fileInputRef.current?.files?.[0];
    if (!file) {
      setDatasetStatus({ text: 'Please select a CSV file first.', isError: true });
      return;
    }
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch('/api/dataset/upload', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) {
      setDatasetStatus({ text: data.error || 'Upload failed.', isError: true });
      return;
    }
    setDatasetStatus({ text: data.message, isError: false });
    fileInputRef.current.value = '';
    await loadDataset(0);
    setShowTable(true);
  };

  const handleGenerate = async () => {
    const res = await fetch('/api/dataset/generate', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) {
      setDatasetStatus({ text: data.error || 'Generation failed.', isError: true });
      return;
    }
    setDatasetStatus({ text: data.message, isError: false });
    await loadDataset(0);
    setShowTable(true);
  };

  const handleRemove = async () => {
    const res = await fetch('/api/dataset', { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) {
      setDatasetStatus({ text: data.error || 'Remove failed.', isError: true });
      return;
    }
    setDatasetStatus({ text: data.message, isError: false });
    await loadDataset(0);
  };

  const latencyDiff =
    sim.rr_avg_response > 0 && sim.ml_avg_response > 0
      ? (sim.rr_avg_response - sim.ml_avg_response).toFixed(1)
      : null;

  const metrics = sim.model_metrics || {};

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon">
              <Zap size={20} />
            </div>
            <div>
              <h1>
                Dynamic Cloud <span>ML Load Balancer</span>
              </h1>
              <p className="subtitle">
                React + Flask Predictive Routing vs. Round Robin Baseline
              </p>
            </div>
          </div>

          <div className="controls">
            <span className={`live-pill ${running ? 'active' : ''}`}>
              <span className="live-dot" />
              {running ? 'Running' : 'Idle'}
            </span>

            <select
              className="speed-select"
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
              aria-label="Simulation speed"
            >
              <option value={500}>Fast (0.5s)</option>
              <option value={900}>Normal (0.9s)</option>
              <option value={1500}>Slow (1.5s)</option>
            </select>

            <button className="primary" onClick={() => setRunning((r) => !r)}>
              {running ? <Pause size={15} /> : <Play size={15} />}
              {running ? 'Pause' : 'Run'}
            </button>
            <button onClick={step}>
              <StepForward size={15} />
              Step
            </button>
            <button onClick={reset}>
              <RotateCcw size={15} />
              Reset
            </button>
            <button
              className={showDataset ? 'active-tab' : ''}
              onClick={toggleDatasetSection}
            >
              <Database size={15} />
              Dataset
            </button>
          </div>
        </div>
      </header>

      <main className="container">
        <section className="stats">
          <div className="stat-card">
            <div className="stat-top">
              <span className="stat-label">Tick / Requests</span>
              <Layers size={16} />
            </div>
            <div className="stat-val">
              {sim.tick} / {sim.total_requests}
            </div>
            <div className="stat-hint">Equal workload per pool</div>
          </div>

          <div className="stat-card accent-pink">
            <div className="stat-top">
              <span className="stat-label">ML Avg Response</span>
              <Sparkles size={16} className="pink" />
            </div>
            <div className="stat-val pink">{sim.ml_avg_response} ms</div>
            <div className="stat-hint">
              {latencyDiff !== null
                ? Number(latencyDiff) >= 0
                  ? `${latencyDiff} ms faster than RR`
                  : `${Math.abs(Number(latencyDiff)).toFixed(1)} ms slower than RR`
                : 'Start simulation to compare'}
            </div>
          </div>

          <div className="stat-card accent-cyan">
            <div className="stat-top">
              <span className="stat-label">Round Robin Avg</span>
              <Gauge size={16} className="cyan" />
            </div>
            <div className="stat-val cyan">{sim.rr_avg_response} ms</div>
            <div className="stat-hint">Cyclic baseline latency</div>
          </div>

          <div className="stat-card">
            <div className="stat-top">
              <span className="stat-label">ML / RR Avg CPU</span>
              <Cpu size={16} />
            </div>
            <div className="stat-val">
              {sim.ml_avg_cpu}% / {sim.rr_avg_cpu}%
            </div>
            <div className="stat-hint">Cluster utilization</div>
          </div>

          <div className="stat-card accent-green">
            <div className="stat-top">
              <span className="stat-label">Model R² / MAE</span>
              <Activity size={16} className="green" />
            </div>
            <div className="stat-val green">
              {metrics.r2 !== undefined
                ? `${metrics.r2.toFixed(3)} / ${metrics.mae.toFixed(2)}`
                : '—'}
            </div>
            <div className="stat-hint">Random Forest Regressor</div>
          </div>
        </section>

        <section className="charts">
          <MetricChart
            title="Average Response Time (ms)"
            tag="Last 30 ticks"
            history={sim.history}
            series={[
              {
                key: 'ml_response',
                label: 'ML Scheduler',
                color: '#f43f8e',
                fill: 'rgba(244, 63, 142, 0.14)',
              },
              {
                key: 'rr_response',
                label: 'Round Robin',
                color: '#38bdf8',
                fill: 'rgba(56, 189, 248, 0.12)',
              },
            ]}
          />
          <MetricChart
            title="Average CPU Utilization (%)"
            tag="Last 30 ticks"
            history={sim.history}
            series={[
              {
                key: 'ml_cpu',
                label: 'ML CPU %',
                color: '#f43f8e',
                fill: 'rgba(244, 63, 142, 0.14)',
              },
              {
                key: 'rr_cpu',
                label: 'RR CPU %',
                color: '#38bdf8',
                fill: 'rgba(56, 189, 248, 0.12)',
              },
            ]}
          />
        </section>

        <section className="pools">
          <ServerPool
            title="ML Predictive Pool"
            tag="Lowest Predicted Load"
            accentClass="pink"
            servers={sim.ml_servers}
            showPredicted
          />
          <ServerPool
            title="Round Robin Pool"
            tag="Cyclic Baseline"
            accentClass="cyan"
            servers={sim.rr_servers}
            showPredicted={false}
          />
        </section>

        {showDataset && (
          <section className="panel" ref={datasetRef}>
            <div className="dataset-header">
              <div>
                <h2>Training Dataset Explorer</h2>
                <p className="subtitle">
                  {dataset
                    ? `${dataset.file} · ${dataset.total_rows.toLocaleString()} rows · ${dataset.columns.length} columns`
                    : datasetError || 'Loading dataset...'}
                </p>
              </div>
              <div className="dataset-actions">
                <button
                  disabled={!dataset}
                  onClick={() => setShowTable((s) => !s)}
                >
                  {showTable ? <EyeOff size={15} /> : <Eye size={15} />}
                  {showTable ? 'Hide Data' : 'Show Data'}
                </button>
                {dataset && (
                  <a className="btn-link primary" href="/api/dataset/download">
                    <Download size={15} />
                    Download CSV
                  </a>
                )}
              </div>
            </div>

            <div className="dataset-manage">
              <input type="file" ref={fileInputRef} accept=".csv" />
              <button onClick={handleUpload}>
                <Upload size={15} />
                Add / Replace CSV
              </button>
              <button onClick={handleGenerate}>
                <RefreshCw size={15} />
                Generate Synthetic Dataset
              </button>
              <button className="danger" disabled={!dataset} onClick={handleRemove}>
                <Trash2 size={15} />
                Remove Dataset
              </button>
            </div>

            {datasetStatus.text && (
              <div className={`status-msg ${datasetStatus.isError ? 'error' : ''}`}>
                {datasetStatus.text}
              </div>
            )}

            {dataset && (
              <div className="summary-grid">
                {dataset.columns.map((col) => {
                  const s = dataset.summary[col];
                  return (
                    <div className="summary-item" key={col}>
                      <strong>{col}</strong>
                      Min {s.min} · Mean {s.mean} · Max {s.max}
                    </div>
                  );
                })}
              </div>
            )}

            {showTable && dataset && (
              <div>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>#</th>
                        {dataset.columns.map((c) => (
                          <th key={c}>{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {dataset.rows.map((row, idx) => (
                        <tr key={offset + idx}>
                          <td>{offset + idx + 1}</td>
                          {dataset.columns.map((c) => (
                            <td key={c}>{row[c]}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="pagination">
                  <span>
                    Showing {dataset.total_rows ? offset + 1 : 0}–
                    {Math.min(offset + dataset.rows.length, dataset.total_rows)} of{' '}
                    {dataset.total_rows.toLocaleString()} rows
                  </span>
                  <div className="controls">
                    <button
                      disabled={offset <= 0}
                      onClick={() => loadDataset(Math.max(0, offset - limit))}
                    >
                      Previous
                    </button>
                    <button
                      disabled={offset + limit >= dataset.total_rows}
                      onClick={() => loadDataset(offset + limit)}
                    >
                      Next
                    </button>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </>
  );
}
