import {
  MODEL_COLORS,
  XAI,
  XAI_METHODS,
  XAI_METRICS,
  FIGURES,
} from '../data/reportData.js'
import FigureCard from './FigureCard.jsx'

function formatMetric(key, value) {
  if (key === 'entropy') return value.toFixed(4)
  return value.toFixed(4)
}

// Find the globally best value per metric (respecting direction).
function bestValues() {
  const best = {}
  for (const m of XAI_METRICS) {
    const all = []
    for (const model of Object.keys(XAI)) {
      for (const method of Object.keys(XAI[model])) {
        all.push(XAI[model][method][m.key])
      }
    }
    best[m.key] = m.direction === 1 ? Math.max(...all) : Math.min(...all)
  }
  return best
}

function isBest(metric, value, best) {
  return Math.abs(value - best[metric.key]) < 1e-9
}

export default function Explainability() {
  const best = bestValues()

  return (
    <>
      <section className="hero">
        <h1>Explainability</h1>
        <p>
          Saliency methods explain where each model looks when classifying a chest X-ray. Each map is
          evaluated quantitatively with four metrics: insertion AUC, deletion AUC, AOPC and entropy —
          all computed across the test set.
        </p>
        <div className="hero-tags">
          <span className="tag">GradCAM</span>
          <span className="tag">Integrated Gradients</span>
          <span className="tag">Gradient×Input</span>
          <span className="tag">Attention Rollout</span>
          <span className="tag">Raw Attention</span>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Quantitative results</h2>
          <span className="lead">Best value per metric is highlighted in green</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Method</th>
                {XAI_METRICS.map((m) => (
                  <th className="num" key={m.key}>
                    {m.label} {m.direction === 1 ? '↑' : '↓'}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.keys(XAI).map((model) =>
                Object.keys(XAI[model]).map((method) => {
                  const row = XAI[model][method]
                  return (
                    <tr key={`${model}-${method}`}>
                      <td>
                        <span className="badge" style={{ background: `${MODEL_COLORS[model]}18`, color: MODEL_COLORS[model] }}>
                          {model}
                        </span>
                      </td>
                      <td style={{ fontWeight: 600 }}>{method}</td>
                      {XAI_METRICS.map((m) => (
                        <td
                          className={`num ${isBest(m, row[m.key], best) ? 'best' : ''}`}
                          key={m.key}
                        >
                          {formatMetric(m.key, row[m.key])}
                        </td>
                      ))}
                    </tr>
                  )
                }),
              )}
            </tbody>
          </table>
        </div>
        <div className="grid grid-4 mt-16">
          {XAI_METRICS.map((m) => (
            <div className="stat" key={m.key}>
              <span className="k">{m.label}</span>
              <span className="v" style={{ fontSize: 17 }}>{m.direction === 1 ? '↑ higher is better' : '↓ lower is better'}</span>
              <span className="s">{m.help}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Methods</h2>
        </div>
        <div className="grid grid-2">
          {Object.keys(XAI_METHODS).map((model) => (
            <div className="card" key={model}>
              <h3>{model}</h3>
              <p className="hint">How each saliency method works</p>
              {Object.entries(XAI_METHODS[model]).map(([method, desc]) => (
                <div key={method} style={{ marginBottom: 12 }}>
                  <strong>{method}</strong>
                  <div className="small muted">{desc}</div>
                </div>
              ))}
            </div>
          ))}
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Generated figures</h2>
        </div>
        <div className="grid grid-2">
          {FIGURES.xai.map((f) => (
            <FigureCard key={f.id} figure={f} span2={f.id === 'cnn_qualitative' || f.id === 'vit_qualitative'} />
          ))}
        </div>
      </section>
    </>
  )
}
