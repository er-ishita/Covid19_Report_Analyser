import {
  META,
  MODEL_COLORS,
  CLASSIFICATION,
  XAI,
  FIGURES,
} from '../data/reportData.js'
import FigureCard from './FigureCard.jsx'

const METRIC_LABELS = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1', label: 'F1 Score' },
]

function ModelCard({ name, onNavigate }) {
  const res = CLASSIFICATION[name]
  const color = MODEL_COLORS[name]
  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <h3 className="mb-0">{name}</h3>
        <span
          className="badge"
          style={{ background: `${color}18`, color }}
        >
          {name === 'ResNet-CNN' ? 'CNN' : 'Transformer'}
        </span>
      </div>
      <p className="hint" style={{ marginTop: 6 }}>
        Test-set accuracy <strong className="mono">{(res.accuracy * 100).toFixed(2)}%</strong>
      </p>
      {METRIC_LABELS.map((m) => (
        <div className="metric-row" key={m.key}>
          <span className="name">{m.label}</span>
          <span className="bar">
            <i style={{ width: `${(res[m.key] * 100).toFixed(1)}%`, background: color }} />
          </span>
          <span className="num">{res[m.key].toFixed(4)}</span>
        </div>
      ))}
      <button className="btn ghost mt-16" onClick={() => onNavigate('classification')}>
        View classification details →
      </button>
    </div>
  )
}

export default function Overview({ onNavigate }) {
  const bestAcc = Math.max(...Object.values(CLASSIFICATION).map((m) => m.accuracy))
  const xaiMethodCount = Object.values(XAI).reduce((n, methods) => n + Object.keys(methods).length, 0)

  return (
    <>
      <section className="hero">
        <h1>COVID-19 Report Analyser</h1>
        <p>
          Interactive dashboard for a complete chest X-ray pipeline: two deep-learning models
          trained from scratch, six saliency methods, four quantitative explainability metrics,
          and a novel anatomy-aware evaluation proposal — plus a live inference demo.
        </p>
        <div className="hero-tags">
          <span className="tag">3-class X-ray classification</span>
          <span className="tag">{META.imageSize} input · {META.epochs} epochs</span>
          <span className="tag">ResNet-style CNN</span>
          <span className="tag">Vision Transformer</span>
          <span className="tag">GradCAM · IntGrad · Attention</span>
        </div>
      </section>

      <section className="grid grid-4">
        <div className="stat">
          <span className="k">Models</span>
          <span className="v">2</span>
          <span className="s">ResNet-CNN & ViT</span>
        </div>
        <div className="stat">
          <span className="k">Best accuracy</span>
          <span className="v">{(bestAcc * 100).toFixed(1)}%</span>
          <span className="s">ResNet-CNN (test set)</span>
        </div>
        <div className="stat">
          <span className="k">XAI methods</span>
          <span className="v">{xaiMethodCount}</span>
          <span className="s">across both models</span>
        </div>
        <div className="stat">
          <span className="k">Classes</span>
          <span className="v">3</span>
          <span className="s">COVID · Normal · Viral Pneumonia</span>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Model performance at a glance</h2>
          <span className="lead">Weighted macro metrics on the held-out test set</span>
        </div>
        <div className="grid grid-2">
          {Object.keys(CLASSIFICATION).map((name) => (
            <ModelCard key={name} name={name} onNavigate={onNavigate} />
          ))}
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>What this dashboard covers</h2>
        </div>
        <div className="grid grid-3">
          <div className="card">
            <h3>🧪 Classification</h3>
            <p className="hint">
              Per-model and per-class metrics, confusion matrices, training curves and the
              model-comparison plot.
            </p>
            <button className="btn ghost" onClick={() => onNavigate('classification')}>Open →</button>
          </div>
          <div className="card">
            <h3>🔍 Explainability</h3>
            <p className="hint">
              Saliency maps (GradCAM, IntGrad, Grad×Input, attention rollout) and the four
              quantitative evaluation metrics.
            </p>
            <button className="btn ghost" onClick={() => onNavigate('explainability')}>Open →</button>
          </div>
          <div className="card">
            <h3>📡 Live inference</h3>
            <p className="hint">
              Upload your own chest X-ray and get real predictions and saliency heatmaps from
              both trained models.
            </p>
            <button className="btn ghost" onClick={() => onNavigate('demo')}>Try it →</button>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="section-head">
          <h2>Snapshot</h2>
        </div>
        <div className="grid grid-2">
          <FigureCard figure={FIGURES.classification.find((f) => f.id === 'metrics_comparison')} />
          <FigureCard figure={FIGURES.classification.find((f) => f.id === 'confusion_matrices')} />
        </div>
      </section>
    </>
  )
}
