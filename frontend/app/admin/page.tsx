"use client";

import { useEffect, useState } from "react";
import { BarChart3, CheckCircle2, Database, Gauge, Layers3, Moon, Sun } from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8017";
type Metrics = { labels: string[]; metrics: any; history: Record<string, number[]>; confusion_matrix: number[][]; train_counts: Record<string, number>; test_counts: Record<string, number>; model_ready: boolean };
const name = (value: string) => value.replaceAll("-", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
const pct = (value?: number) => value == null ? "-" : `${(value * 100).toFixed(2)}%`;

type ChartSeries = { values: number[]; color: string; label: string };

function Chart({ series, label, percent = false }: { series: ChartSeries[]; label: string; percent?: boolean }) {
  const available = series.filter((item) => item.values?.length);
  if (!available.length) return <div className="admin-empty-chart">Belum ada data training.</div>;
  const values = available.flatMap((item) => item.values);
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const min = percent ? 0 : Math.min(0, rawMin);
  const max = percent ? 1 : Math.max(rawMax, 1);
  const range = max - min || 1;
  const pointFor = (value: number, index: number, length: number) => `${8 + (index / Math.max(length - 1, 1)) * 90},${86 - ((value - min) / range) * 72}`;
  const format = (value: number) => percent ? `${Math.round(value * 100)}%` : value.toFixed(2);
  const length = Math.max(...available.map((item) => item.values.length));
  return <div className="admin-chart-wrap">
    <div className="admin-chart-plot">
      <div className="admin-y-axis"><span>{format(max)}</span><span>{format(min + range / 2)}</span><span>{format(min)}</span></div>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label={label}><title>{label}</title><path d="M8 14H98 M8 50H98 M8 86H98" className="admin-grid-line" />{available.map((item) => <polyline key={item.label} points={item.values.map((value, index) => pointFor(value, index, item.values.length)).join(" ")} fill="none" stroke={item.color} strokeWidth="2.2" vectorEffect="non-scaling-stroke" />)}</svg>
    </div>
    <div className="admin-chart-axis"><span>Epoch 1</span><span>Epoch {Math.ceil(length / 2)}</span><span>Epoch {length}</span></div>
    <div className="admin-chart-legend">{available.map((item) => <span key={item.label}><i style={{ backgroundColor: item.color }} />{item.label}</span>)}</div>
  </div>;
}

type MccZone = "negative" | "moderate" | "strong";

function MccGauge({ value }: { value?: number }) {
  const [hoveredZone, setHoveredZone] = useState<MccZone | null>(null);
  const safeValue = typeof value === "number" && Number.isFinite(value) ? Math.max(-1, Math.min(1, value)) : null;
  const currentZone: MccZone = safeValue == null ? "moderate" : safeValue < 0 ? "negative" : safeValue < 0.5 ? "moderate" : "strong";
  const activeZone = hoveredZone || currentZone;
  const zones: Array<{ id: MccZone; label: string; range: string; description: string }> = [
    { id: "negative", label: "Rendah", range: "−1 sampai 0", description: "Hubungan prediksi dan label aktual masih lemah atau berlawanan." },
    { id: "moderate", label: "Sedang", range: "0 sampai 0,5", description: "Model sudah menangkap pola, tetapi masih perlu perbaikan konsistensi." },
    { id: "strong", label: "Kuat", range: "0,5 sampai 1", description: "Prediksi model konsisten dengan label aktual pada data pengujian." },
  ];
  const markerPosition = safeValue == null ? 50 : ((safeValue + 1) / 2) * 100;
  return <div className="mcc-interaction">
    <div className="mcc-gauge" role="group" aria-label="Gauge interaktif Matthews Correlation Coefficient">
      <div className="mcc-zones">{zones.map((zone) => <button key={zone.id} type="button" className={`mcc-zone mcc-zone-${zone.id} ${activeZone === zone.id ? "is-active" : ""}`} onMouseEnter={() => setHoveredZone(zone.id)} onMouseLeave={() => setHoveredZone(null)} onFocus={() => setHoveredZone(zone.id)} onBlur={() => setHoveredZone(null)} onClick={() => setHoveredZone(zone.id)} aria-label={`Pilih zona MCC ${zone.label}`}><span>{zone.label}</span></button>)}</div>
      {safeValue != null && <span className="mcc-marker" style={{ left: `${markerPosition}%` }} aria-label={`Nilai MCC saat ini ${safeValue.toFixed(4)}`} />}
      <div className="mcc-value">{safeValue == null ? "-" : safeValue.toFixed(4)}<small>MCC macro</small></div>
    </div>
    <div className="mcc-scale" aria-hidden="true"><span>-1</span><span>0</span><span>1</span></div>
    <div className={`mcc-detail mcc-detail-${activeZone}`} aria-live="polite"><div><strong>{zones.find((zone) => zone.id === activeZone)?.label}</strong><span>{zones.find((zone) => zone.id === activeZone)?.range}</span></div><p>{zones.find((zone) => zone.id === activeZone)?.description}</p></div>
    <p className="mcc-hint">Arahkan cursor atau klik zona gauge untuk melihat interpretasinya.</p>
  </div>;
}

export default function AdminPage() {
  const [data, setData] = useState<Metrics | null>(null);
  const [dark, setDark] = useState(true);
  const [error, setError] = useState("");
  useEffect(() => { fetch(`${API_URL}/api/metrics`).then(async (response) => { const payload = await response.json(); if (!response.ok) throw new Error(payload.detail || "API gagal"); return payload; }).then(setData).catch((requestError) => setError(requestError instanceof Error ? requestError.message : "Backend belum aktif.")); }, []);
  const metrics = data?.metrics || {}; const history = data?.history || {}; const mcc = metrics.mcc || {};
  const trainTotal = data ? Object.values(data.train_counts).reduce((sum, value) => sum + value, 0) : 0;
  const testTotal = data ? Object.values(data.test_counts).reduce((sum, value) => sum + value, 0) : 0;
  const matrixMax = Math.max(...(data?.confusion_matrix.flat() || [1]));
  const modelStatus = data == null ? "Menunggu API" : data.model_ready ? "Model Aktif" : "Model Offline";
  return <main className={`reference-admin ${dark ? "" : "reference-light"}`}>
    <nav className="admin-reference-nav"><a href="/" className="reference-brand"><span className="reference-logo"><img src="/banana-hero.png" alt="" /></span><strong>BananaSense</strong><small>LAPORAN EVALUASI MODEL</small></a><div className="admin-nav-links"><a className="active" href="#dashboard">Dashboard</a><a href="#dataset">Dataset</a><a href="#evaluasi">Evaluasi Model</a><a href="#training">Grafik Training</a><a href="#gradient">Gradient Descent</a></div><div className="admin-nav-actions"><span className={`admin-model-pill ${modelStatus !== "Model Aktif" ? "offline" : ""}`}><i /> {modelStatus}</span><button className="reference-theme" onClick={() => setDark(!dark)}>{dark ? <Sun size={16} /> : <Moon size={16} />} {dark ? "Terang" : "Gelap"}</button></div></nav>
    {error && <p className="admin-error">{error}</p>}
    <section id="dashboard" className="admin-reference-header"><div><span className="reference-kicker">ADMIN &nbsp;›&nbsp; DASHBOARD</span><h1>Dashboard Evaluasi Model</h1><p>Pantau performa model klasifikasi kematangan pisang.</p></div><div className="admin-updated"><span className={`admin-model-pill ${data?.model_ready === false ? "offline" : ""}`}><i /> {data?.model_ready === false ? "Model Offline" : "Model Aktif"}</span><small>Pembaruan terakhir: hari ini</small></div></section>
    <section className="admin-stat-grid"><a className="admin-stat" href="#evaluasi"><span>Akurasi pengujian</span><strong>{pct(metrics.test_accuracy)}</strong><small>Hasil data test · Lihat laporan</small><b className="stat-icon"><Gauge size={19} /></b></a><a className="admin-stat" href="#mcc"><span>MCC macro</span><strong>{mcc.macro == null ? "-" : mcc.macro.toFixed(4)}</strong><small>Konsistensi prediksi · Buka detail</small><b className="stat-icon yellow"><CheckCircle2 size={19} /></b></a><a className="admin-stat" href="#training"><span>Epoch terbaik</span><strong>{metrics.best_epoch || "-"}</strong><small>Dari {metrics.epochs_completed || 30} epoch · Lihat grafik</small><b className="stat-icon blue"><Layers3 size={19} /></b></a><a className="admin-stat" href="#dataset"><span>Jumlah data uji</span><strong>{testTotal || "-"}</strong><small>4 kelas kematangan · Lihat dataset</small><b className="stat-icon peach"><Database size={19} /></b></a></section>
    <section id="dataset" className="admin-main-grid"><div className="admin-reference-card"><div className="admin-card-heading"><div><h2>Ringkasan dataset</h2><p>Distribusi data pada setiap kelas</p></div><span>{trainTotal + testTotal} total data</span></div><div className="admin-dataset-summary"><div><small>Data training</small><strong>{trainTotal}</strong></div><div><small>Data testing</small><strong>{testTotal}</strong></div><div><small>Jumlah kelas</small><strong>{data?.labels?.length || 4}</strong></div></div><div className="admin-bars">{(data?.labels || []).map((label) => { const total = (data?.train_counts[label] || 0) + (data?.test_counts[label] || 0); return <div key={label}><span>{name(label)}</span><i><b style={{ width: `${(total / Math.max(trainTotal + testTotal, 1)) * 100}%` }} /></i><strong>{total}</strong></div>; })}</div><table className="admin-data-table"><thead><tr><th>Kelas</th><th>Data train</th><th>Data test</th></tr></thead><tbody>{(data?.labels || []).map((label) => <tr key={label}><td><i />{name(label)}</td><td>{data?.train_counts[label] || 0}</td><td>{data?.test_counts[label] || 0}</td></tr>)}</tbody></table></div>
      <div id="mcc" className="admin-reference-card admin-mcc-card"><div className="admin-card-heading"><div><h2>Matthews Correlation Coefficient</h2><p>Konsistensi prediksi seluruh kelas</p></div><span className="mcc-interactive-badge">Interaktif</span></div><MccGauge value={mcc.macro} /></div></section>
    <section id="evaluasi" className="admin-reference-card admin-report-card"><div className="admin-card-heading"><div><h2>Classification report</h2><p>Metrik evaluasi performa untuk setiap kelas</p></div><BarChart3 size={21} /></div><div className="admin-table-scroll"><table className="admin-report-table"><thead><tr><th>Kelas</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>MCC</th><th>Jumlah data</th></tr></thead><tbody>{(data?.labels || []).map((label) => { const row = metrics.classification_report?.[label] || {}; return <tr key={label}><td><i />{name(label)}</td><td><b>{pct(row.precision)}</b></td><td><b>{pct(row.recall)}</b></td><td><b>{pct(row["f1-score"])}</b></td><td><b>{mcc.per_class?.[label]?.toFixed(4) || "-"}</b></td><td>{data?.test_counts[label] || 0}</td></tr>; })}</tbody></table></div></section>
    <section className="admin-main-grid admin-bottom-grid"><div className="admin-reference-card"><div className="admin-card-heading"><div><h2>Confusion matrix</h2><p>Perbandingan label aktual dan hasil prediksi</p></div></div><div className="admin-matrix">{(data?.confusion_matrix || []).map((row, rowIndex) => row.map((value, columnIndex) => <div key={`${rowIndex}-${columnIndex}`} style={{ opacity: Math.max(.28, Math.min(1, value / matrixMax + .2)) }}>{value}<small>{name(data?.labels[rowIndex] || "")} → {name(data?.labels[columnIndex] || "")}</small></div>))}</div><p className="admin-info-note">Baris menunjukkan label aktual, sedangkan kolom menunjukkan hasil prediksi model.</p></div><div className="admin-reference-card"><div className="admin-card-heading"><div><h2>Informasi model</h2><p>Konfigurasi model yang sedang aktif</p></div></div><div className="admin-model-info"><strong>BananaSense CNN <span>Aktif</span></strong><p>Input gambar <b>160 × 160 piksel</b></p><p>Jumlah kelas <b>{data?.labels?.length || 4}</b></p><p>Optimizer <b>Adam</b></p><p>Best epoch <b>{metrics.best_epoch || "-"}</b></p><p>Test accuracy <b>{pct(metrics.test_accuracy)}</b></p><p>Model source <b>Local</b></p></div></div></section>
    <section id="training" className="admin-reference-section"><div className="admin-section-heading"><div><span className="reference-kicker">RIWAYAT TRAINING</span><h2>Grafik training</h2><p>Skala vertikal dan nilai setiap garis mengikuti data dari API.</p></div><span>Epoch terbaik: {metrics.best_epoch || "-"}</span></div><div className="admin-main-grid"><div className="admin-reference-card"><div className="admin-card-heading"><div><h2>Perubahan loss</h2><p>Nilai kesalahan model per epoch</p></div></div><Chart series={[{ values: history.loss || [], color: "#6cc88a", label: "Train" }, { values: history.val_loss || [], color: "#e5ad4c", label: "Validasi" }]} label="Perubahan loss train dan validasi" /><p className="admin-info-note">Loss yang semakin rendah menunjukkan kesalahan prediksi model semakin kecil.</p></div><div className="admin-reference-card"><div className="admin-card-heading"><div><h2>Perubahan akurasi</h2><p>Performa ketepatan model per epoch</p></div></div><Chart series={[{ values: history.accuracy || [], color: "#6cc88a", label: "Train" }, { values: history.val_accuracy || [], color: "#e5ad4c", label: "Validasi" }]} percent label="Perubahan akurasi train dan validasi" /><p className="admin-info-note">Akurasi menunjukkan proporsi prediksi yang benar pada setiap epoch.</p></div></div></section>
    <section id="gradient" className="admin-reference-card admin-gradient-card"><div className="admin-section-heading"><div><span className="reference-kicker">GRADIENT DESCENT</span><h2>Proses pembelajaran model</h2><p>Perubahan gradien selama proses optimasi bobot model.</p></div><div className="admin-equation">θ<sub>t+1</sub> = θ<sub>t</sub> − η × ∇J(θ<sub>t</sub>)</div></div><div className="admin-gradient-layout"><div className="admin-gradient-stats"><div><small>Gradien awal</small><strong>{history.gradient_norm?.[0]?.toFixed(4) || "-"}</strong><span>Epoch 1</span></div><div><small>Gradien akhir</small><strong>{history.gradient_norm?.at(-1)?.toFixed(4) || "-"}</strong><span>Epoch {history.gradient_norm?.length || "-"}</span></div><div><small>Learning rate terakhir</small><strong>{history.learning_rate?.at(-1)?.toExponential(2) || "-"}</strong><span>Adam optimizer</span></div></div><div className="admin-gradient-chart"><Chart series={[{ values: history.gradient_norm || [], color: "#d78a32", label: "Gradient norm" }]} label="Gradient norm per epoch" /></div></div><p className="admin-info-note">Grafik dapat naik dan turun karena bobot diperbarui pada setiap batch. Perubahan ini normal selama model terus memperbaiki hasil prediksi.</p></section>
    <footer className="admin-reference-footer"><span>BananaSense Admin &nbsp;·&nbsp; Panel evaluasi model klasifikasi pisang</span><span><i /> API Aktif &nbsp;&nbsp; Port lokal: 8017</span></footer>
  </main>;
}
