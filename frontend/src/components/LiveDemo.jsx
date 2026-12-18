import { useRef, useState } from 'react'
import { predict, getApiBase } from '../api/client.js'
import { CLASS_COLORS, MODEL_COLORS } from '../data/reportData.js'

const CLASS_BADGE = {
  COVID: 'covid',
  Normal: 'normal',
  'Viral Pneumonia': 'pneumonia',
}

const MODEL_ORDER = ['ResNet-CNN', 'ViT']

export default function LiveDemo() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [modelSel, setModelSel] = useState('both')
  const [apiUrl, setApiUrl] = useState(getApiBase())
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [drag, setDrag] = useState(false)
  const inputRef = useRef(null)

  function handleFile(f) {
    setResult(null)
    setError(null)
    if (!f) return
    setFile(f)
    const url = URL.createObjectURL(f)
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old)
      return url
    })
  }

  async function run() {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const data = await predict(file, modelSel, apiUrl)
      setResult(data)
    } catch (e) {
      setError(e.message || String(e))
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <section className="hero">
        <h1>Live inference demo</h1>
        <p>
          Upload a chest X-ray (JPG/PNG) and both trained models return their prediction,
          confidence and a saliency heatmap. This calls a FastAPI backend running PyTorch —
          see the README for how to launch it locally or deploy it.
        </p>
        <div className="hero-tags">
          <span className="tag">ResNet-CNN</span>
          <span className="tag">Vision Transformer</span>
          <span className="tag">GradCAM</span>
          <span className="tag">Attention rollout</span>
        </div>
      </section>

      <section className="grid grid-2">
        <div className="card">
          <h3>1 · Choose an X-ray</h3>
          <p className="hint">Drag & drop or click to select a chest X-ray image.</p>
          <div
            className={`dropzone${drag ? ' drag' : ''}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDrag(false)
              const f = e.dataTransfer.files?.[0]
              if (f) handleFile(f)
            }}
          >
            <div className="dz-icon">🫁</div>
            <p className="dz-main">Drop an X-ray here, or click to browse</p>
            <p>Supports JPG, PNG, JPEG · images are resized to 224×224 server-side</p>
          </div>
          <input
            ref={inputRef}
            type="file"
            accept="image/png,image/jpeg,image/jpg"
            style={{ display: 'none' }}
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
          {preview && (
            <div className="mt-16" style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
              <img src={preview} alt="Selected X-ray" style={{ width: 120, borderRadius: 10, border: '1px solid var(--border)' }} />
              <div className="small">
                <strong>{file.name}</strong>
                <div className="muted">{(file.size / 1024).toFixed(0)} KB</div>
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <h3>2 · Configure & run</h3>
          <p className="hint">Pick the model(s) to query and the backend endpoint.</p>
          <div className="small" style={{ marginBottom: 6 }}><strong>Model</strong></div>
          <div className="seg">
            {[
              { id: 'both', label: 'Both' },
              { id: 'cnn', label: 'ResNet-CNN' },
              { id: 'vit', label: 'ViT' },
            ].map((o) => (
              <button
                key={o.id}
                className={modelSel === o.id ? 'active' : ''}
                onClick={() => setModelSel(o.id)}
              >
                {o.label}
              </button>
            ))}
          </div>

          <div className="small mt-16" style={{ marginBottom: 6 }}><strong>Backend URL</strong></div>
          <input
            type="text"
            className="mono small"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            style={{
              width: '100%',
              padding: '9px 12px',
              borderRadius: 8,
              border: '1px solid var(--border)',
              fontFamily: 'var(--mono)',
            }}
            spellCheck={false}
          />

          <div className="controls">
            <button className="btn primary" onClick={run} disabled={!file || loading}>
              {loading ? <><span className="spinner" />Analysing…</> : '🔬 Analyse X-ray'}
            </button>
            <button
              className="btn ghost"
              onClick={() => { setFile(null); setPreview(null); setResult(null); setError(null); if (inputRef.current) inputRef.current.value = '' }}
            >
              Reset
            </button>
          </div>
          <p className="small muted mt-16">
            Local backend default: <code className="mono">{getApiBase()}</code>. Start it with
            <code className="mono"> python -m uvicorn app.main:app</code> in the <code className="mono">backend/</code> folder.
          </p>
        </div>
      </section>

      {error && (
        <section className="section">
          <div className="error-box">
            <strong>Could not reach the inference backend.</strong>
            <p className="mb-0 mt-16 small">
              {error}. Make sure the FastAPI server is running at <code>{apiUrl}</code> and CORS is
              enabled, then try again. For a hosted demo, set <code className="mono">VITE_API_BASE_URL</code> to your
              deployed backend before building.
            </p>
          </div>
        </section>
      )}

      {result && (
        <section className="section">
          <div className="section-head">
            <h2>Results</h2>
            {result.image && (
              <img
                src={result.image}
                alt="Analysed X-ray"
                style={{ width: 140, borderRadius: 10, border: '1px solid var(--border)' }}
              />
            )}
          </div>
          <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap' }}>
            {MODEL_ORDER.filter((m) => result.models?.[m]).map((m) => {
              const r = result.models[m]
              const color = MODEL_COLORS[m]
              const badgeClass = CLASS_BADGE[r.prediction] || 'covid'
              return (
                <div className="pred-card" key={m}>
                  <div className="pred-top">
                    <span className="badge" style={{ background: `${color}18`, color }}>{m}</span>
                    <span className="pred-conf">{(r.confidence * 100).toFixed(1)}% confident</span>
                  </div>
                  <div className="pred-class">
                    <span className={`badge ${badgeClass}`} style={{ fontSize: 15, padding: '6px 14px' }}>
                      {r.prediction}
                    </span>
                  </div>
                  <div className="mt-16">
                    {r.probabilities.map((p) => (
                      <div className="prob-row" key={p.class}>
                        <span className="nm">{p.class}</span>
                        <span className="bar">
                          <i
                            style={{
                              width: `${(p.prob * 100).toFixed(1)}%`,
                              background: CLASS_COLORS[p.class] || color,
                            }}
                          />
                        </span>
                        <span className="pv">{(p.prob * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                  {r.saliency && (
                    <div className="saliency mt-16">
                      <div className="small muted" style={{ marginBottom: 8 }}>
                        Saliency heatmap — where the model focused
                      </div>
                      <img src={r.saliency} alt={`${m} saliency map`} />
                    </div>
                  )}
                </div>
              )
            })}
          </div>
          <p className="small muted mt-16">
            ⚠️ Research prototype for educational use only — not a medical device and not for clinical
            diagnosis.
          </p>
        </section>
      )}
    </>
  )
}
