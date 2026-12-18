import { useState } from 'react'
import Header from './components/Header.jsx'
import Footer from './components/Footer.jsx'
import Overview from './components/Overview.jsx'
import Classification from './components/Classification.jsx'
import Explainability from './components/Explainability.jsx'
import Bonus from './components/Bonus.jsx'
import LiveDemo from './components/LiveDemo.jsx'

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'classification', label: 'Classification' },
  { id: 'explainability', label: 'Explainability' },
  { id: 'bonus', label: 'Bonus · ACFS' },
  { id: 'demo', label: 'Live Demo' },
]

export default function App() {
  const [tab, setTab] = useState('overview')

  return (
    <>
      <Header tabs={TABS} active={tab} onChange={setTab} />
      <main className="page">
        {tab === 'overview' && <Overview onNavigate={setTab} />}
        {tab === 'classification' && <Classification />}
        {tab === 'explainability' && <Explainability />}
        {tab === 'bonus' && <Bonus />}
        {tab === 'demo' && <LiveDemo />}
      </main>
      <Footer />
    </>
  )
}
