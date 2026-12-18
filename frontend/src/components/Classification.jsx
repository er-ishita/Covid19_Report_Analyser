import {
  META,
  CLASS_NAMES,
  CLASS_COLORS,
  MODEL_COLORS,
  CLASSIFICATION,
  FIGURES,
} from '../data/reportData.js'
import FigureCard from './FigureCard.jsx'

function pct(v) {
  return (v * 100).toFixed(1) + '%'
}

function PerClassTable({ name }) {
  const res = CLASSIFICATION[name]
  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h3 className="mb-0">{name} — per-class metrics</h3>
        <span className="badge" style={{ background: `${MODEL_COLORS[name]}18`, color: MODEL_COLORS[name] }}>
          {name === 'ResNet-CNN' ? 'CNN' : 'Transformer'}
        </span>
      </div>
      <p className="hint" style={{ marginTop: 6 }}>
        {res.perClass[0].support} test images per class · {CLASS_NAMES.length} classes
      </p>
      <div className="table-wrap" style={{ boxShadow: 'none', border: '1px solid var(--border)' }}>
        <table>
          <thead>
            <tr>
              <th>Class</th>
              <th className="num">Precision</th>
              <th className="num">Recall</th>
              <th className="num">F1</th>
              <th className="num">Support</th>
            </tr>
          </thead>
          <tbody>
            {res.perClass.map((row) => (
              <tr key={row.label}>
                <td>
                  <span className="badge" style={{ background: `${CLASS_COLORS[row.label]}18`, color: CLASS_COLORS[row.label] }}>
                    {row.label}
                  </span>
                </td>
                <td className="num">{row.precision.toFixed(2)}</td>
                <td className="num">{row.recall.toFixed(2)}</td>
                <td className="num">{row.f1.toFixed(2)}</td>
                <td className="num">{row.support}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function Classification() {
  const models = Object.keys(CLASSIFICATION)
  const figures = FIGURES.classification

  return (
    <>
      <section className="hero">
        <h1>Classification</h1>
        <p>
          Two models trained from scratch on {META.imageSize} chest X-rays: a ResNet-style CNN and a
          Vision Transformer. The table compares weighted macro metrics on the test set; the
          per-class tables break precision, recall and F1 down per pathology.
        </p>
        <div className="hero-tags">
          <span className="tag">{META.dataset}</span>
          <span className="tag">{META.epochs} epochs</span>
          <span className="tag">AdamW · label smoothing · cosine LR</span>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Test-set summary</h2>
          <span className="lead">Higher is better for every metric</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">Accuracy</th>
                <th className="num">Precision</th>
                <th className="num">Recall</th>
                <th className="num">F1 Score</th>
              </tr>
            </thead>
            <tbody>
              {models.map((name) => {
                const r = CLASSIFICATION[name]
                const best = name === 'ResNet-CNN'
                return (
                  <tr key={name}>
                    <td>
                      <span className="badge" style={{ background: `${MODEL_COLORS[name]}18`, color: MODEL_COLORS[name] }}>
                        {name}
                      </span>
                      {best && <span className="badge up" style={{ marginLeft: 8 }}>best</span>}
                    </td>
                    <td className={`num ${best ? 'best' : ''}`}>{r.accuracy.toFixed(4)}</td>
                    <td className="num">{r.precision.toFixed(4)}</td>
                    <td className="num">{r.recall.toFixed(4)}</td>
                    <td className="num">{r.f1.toFixed(4)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <p className="small muted mt-16">
          Metrics are macro-weighted over the three classes. The ResNet-CNN comfortably
          outperforms the ViT on this dataset, with a {pct(CLASSIFICATION['ResNet-CNN'].accuracy - CLASSIFICATION.ViT.accuracy)} accuracy gap.
        </p>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Per-class metrics</h2>
        </div>
        <div className="grid grid-2">
          {models.map((name) => (
            <PerClassTable key={name} name={name} />
          ))}
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Generated figures</h2>
        </div>
        <div className="grid grid-2">
          {figures.map((f) => (
            <FigureCard key={f.id} figure={f} />
          ))}
        </div>
      </section>
    </>
  )
}
