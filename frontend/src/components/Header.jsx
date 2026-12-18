export default function Header({ tabs, active, onChange }) {
  return (
    <header className="site-header">
      <div className="header-inner">
        <a className="brand" href="#top" onClick={(e) => { e.preventDefault(); onChange('overview') }}>
          <span className="brand-mark">C19</span>
          <span className="brand-text">
            <span className="brand-title">COVID-19 Report Analyser</span>
            <span className="brand-sub">Chest X-Ray Classification & Explainability</span>
          </span>
        </a>
        <nav className="nav" aria-label="Primary">
          {tabs.map((t) => (
            <button
              key={t.id}
              className={`nav-btn${active === t.id ? ' active' : ''}`}
              onClick={() => onChange(t.id)}
              aria-current={active === t.id ? 'page' : undefined}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </div>
    </header>
  )
}
