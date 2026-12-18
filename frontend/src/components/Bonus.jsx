import {
  MODEL_COLORS,
  BONUS_METHODS,
  BONUS_METRICS,
  STATISTICAL_VALIDATION,
  FIGURES,
} from '../data/reportData.js'
import FigureCard from './FigureCard.jsx'

const LIMITATIONS = [
  { issue: 'Baseline sensitivity', affected: 'Insertion, Deletion, IntGrad' },
  { issue: 'Pixel independence assumption (out-of-distribution perturbations)', affected: 'Insertion, Deletion, AOPC' },
  { issue: 'No clinical correspondence with real anatomy', affected: 'All standard metrics' },
  { issue: 'Entropy is marginalisation-blind (ignores magnitude)', affected: 'Entropy' },
]

export default function Bonus() {
  const models = Object.keys(BONUS_METHODS)
  const figs = FIGURES.bonus

  return (
    <>
      <section className="hero">
        <h1>Bonus — Novel Evaluation</h1>
        <p>
          The bonus task identifies blind spots in standard saliency metrics, proposes the
          <strong> Anatomy-Constrained Faithfulness Score (ACFS)</strong>, introduces two novel
          metrics (CWSC, SSI) and a novel ViT method (GGAF), then validates them experimentally.
        </p>
        <div className="hero-tags">
          <span className="tag">ACFS proposal</span>
          <span className="tag">CWSC ★</span>
          <span className="tag">SSI ★</span>
          <span className="tag">GGAF (ViT)</span>
          <span className="tag">Wilcoxon + Bonferroni</span>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Limitations of current metrics</h2>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Limitation</th>
                <th>Affected metrics</th>
              </tr>
            </thead>
            <tbody>
              {LIMITATIONS.map((l) => (
                <tr key={l.issue}>
                  <td style={{ fontWeight: 600 }}>{l.issue}</td>
                  <td>{l.affected}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <div className="callout purple">
          <strong>ACFS — Anatomy-Constrained Faithfulness Score.</strong> Instead of perturbing
          arbitrary pixels, ACFS checks whether a saliency map's peaks align with medically plausible
          anatomy (lung fields) and perturbs whole anatomical regions — keeping perturbations
          in-distribution. <code className="mono">ACFS = Anatomy Score × Region-weighted Faithfulness</code>.
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Novel metrics — CWSC & SSI</h2>
          <span className="lead">CWSC: robustness · SSI: spatial focus (both ↑ better)</span>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Method</th>
                {BONUS_METRICS.map((m) => (
                  <th className="num" key={m.key}>
                    {m.label} {m.direction === 1 ? '↑' : '↓'}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {models.map((model) =>
                Object.keys(BONUS_METHODS[model]).map((method) => {
                  const row = BONUS_METHODS[model][method]
                  const isNovel = method === 'GGAF'
                  return (
                    <tr key={`${model}-${method}`}>
                      <td>
                        <span className="badge" style={{ background: `${MODEL_COLORS[model]}18`, color: MODEL_COLORS[model] }}>
                          {model}
                        </span>
                      </td>
                      <td style={{ fontWeight: 600 }}>
                        {method}
                        {isNovel && <span className="badge" style={{ marginLeft: 8, background: '#f3e8fd', color: '#7c3aed' }}>novel</span>}
                      </td>
                      {BONUS_METRICS.map((m) => (
                        <td className="num" key={m.key}>
                          {row[m.key].toFixed(4)}
                        </td>
                      ))}
                    </tr>
                  )
                }),
              )}
            </tbody>
          </table>
        </div>
        <div className="grid grid-2 mt-16">
          {BONUS_METRICS.map((m) => (
            <div className="stat" key={m.key}>
              <span className="k">{m.label}</span>
              <span className="v" style={{ fontSize: 16 }}>{m.direction === 1 ? '↑ higher is better' : '↓ lower is better'}</span>
              <span className="s">{m.help}</span>
            </div>
          ))}
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Statistical validation</h2>
          <span className="lead">{STATISTICAL_VALIDATION.note}</span>
        </div>
        <div className="grid grid-4">
          <div className="stat">
            <span className="k">Test</span>
            <span className="v" style={{ fontSize: 18 }}>Wilcoxon</span>
            <span className="s">signed-rank</span>
          </div>
          <div className="stat">
            <span className="k">Comparisons</span>
            <span className="v">{STATISTICAL_VALIDATION.nComparisons}</span>
            <span className="s">pairwise tests</span>
          </div>
          <div className="stat">
            <span className="k">Corrected α</span>
            <span className="v mono" style={{ fontSize: 20 }}>{STATISTICAL_VALIDATION.bonferroniAlpha.toFixed(4)}</span>
            <span className="s">Bonferroni</span>
          </div>
          <div className="stat">
            <span className="k">Significant</span>
            <span className="v">{STATISTICAL_VALIDATION.rows.filter((r) => r.significant).length}</span>
            <span className="s">at corrected α</span>
          </div>
        </div>
        <div className="table-wrap mt-16">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Comparison</th>
                <th>Metric</th>
                <th className="num">p-value</th>
                <th>Significant</th>
              </tr>
            </thead>
            <tbody>
              {STATISTICAL_VALIDATION.rows.map((r, i) => (
                <tr key={i}>
                  <td>
                    <span className="badge" style={{ background: `${MODEL_COLORS[r.model]}18`, color: MODEL_COLORS[r.model] }}>
                      {r.model}
                    </span>
                  </td>
                  <td style={{ fontWeight: 600 }}>{r.comparison}</td>
                  <td>{r.metric}</td>
                  <td className="num">{r.p.toFixed(4)}</td>
                  <td>
                    <span className={`badge ${r.significant ? 'up' : 'down'}`}>
                      {r.significant ? 'yes' : 'no'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Generated figures</h2>
        </div>
        <div className="grid grid-2">
          {figs.map((f) => (
            <FigureCard key={f.id} figure={f} span2={f.id === 'ggaf_qualitative'} />
          ))}
        </div>
      </section>
    </>
  )
}
