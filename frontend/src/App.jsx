import { lazy, Suspense, useEffect, useState } from 'react'
import { LoaderCircle } from 'lucide-react'
import { Route, Routes, useLocation } from 'react-router-dom'
import Layout from './components/Layout.jsx'
import Home from './pages/Home.jsx'
import { API_BASE } from './data.js'

const Detection = lazy(() => import('./pages/Detection.jsx'))
const Datasets = lazy(() => import('./pages/Datasets.jsx'))
const Evaluation = lazy(() => import('./pages/Evaluation.jsx'))
const Library = lazy(() => import('./pages/Library.jsx'))
const History = lazy(() => import('./pages/History.jsx'))
const About = lazy(() => import('./pages/About.jsx'))
function NotFound() { return <section className="empty-state"><h1>That path wandered off.</h1><a className="button button-green" href="/">Back to the home page</a></section> }
function RouteLoading() { return <div className="empty-state"><LoaderCircle className="spin"/><strong>Opening your workspace…</strong></div> }

export default function App() {
  const [status, setStatus] = useState(null); const [historyKey, setHistoryKey] = useState(0)
  function refreshHistory() { setHistoryKey(value => value + 1) }
  useEffect(() => {
    let active = true
    fetch(`${API_BASE}/api/status`).then(r => { if (!r.ok) throw new Error('API unavailable'); return r.json() }).then(body => { if (active) setStatus(body) }).catch(() => { if (active) setStatus({ready:false,unavailable:true,classes:0}) })
    return () => { active = false }
  }, [])
  return <Layout status={status}><Suspense fallback={<RouteLoading/>}><Routes><Route path="/" element={<Home status={status}/>} /><Route path="/detect" element={<Detection status={status} refreshHistory={refreshHistory}/>} /><Route path="/datasets" element={<Datasets status={status}/>} /><Route path="/evaluation" element={<Evaluation status={status}/>} /><Route path="/library" element={<Library/>} /><Route path="/history" element={<History refreshKey={historyKey}/>} /><Route path="/about" element={<About/>} /><Route path="*" element={<NotFound/>}/></Routes></Suspense></Layout>
}
