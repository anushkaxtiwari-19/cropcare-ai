import { useState } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { Icon } from './Icons.jsx'
import { navigation } from '../data.js'

const iconMap = { home: 'Sprout', scan: 'ScanLine', dataset: 'Database', chart: 'BarChart3', book: 'BookOpen', history: 'Clock3' }
const names = { '/': 'Your fields, in focus', '/detect': 'Plant health check', '/datasets': 'Explore your data', '/evaluation': 'Model performance', '/library': 'Plant health library', '/history': 'Your recent checks', '/about': 'Our growing purpose' }

export default function Layout({ status, children }) {
  const [open, setOpen] = useState(false)
  const location = useLocation()
  const healthy = Boolean(status?.ready)
  const currentTitle = names[location.pathname] || 'CropCare AI'
  return <div className="app-shell">
    {open && <button className="mobile-shade" aria-label="Close navigation" onClick={() => setOpen(false)} />}
    <aside className={`sidebar ${open ? 'sidebar-open' : ''}`}>
      <Link className="brand" to="/" onClick={() => setOpen(false)}><span className="brand-symbol"><Icon name="Sprout" size={22} /></span><span>cropcare<span className="brand-dot">.</span><small>FIELD INTELLIGENCE</small></span></Link>
      <div className="workspace-label">YOUR WORKSPACE</div>
      <nav className="side-nav" aria-label="Main navigation">{navigation.map(item => <NavLink key={item.path} to={item.path} end={item.path === '/'} onClick={() => setOpen(false)} className={({ isActive }) => `nav-item ${isActive ? 'nav-active' : ''}`}><Icon name={iconMap[item.icon]} size={18} strokeWidth={1.8} /><span>{item.label}</span>{item.path === '/detect' && !healthy && <span className="nav-pill">TRY</span>}</NavLink>)}</nav>
      <div className="sidebar-bottom"><div className={`model-mini ${healthy ? 'model-mini-ready' : ''}`}><span className="model-indicator" /><div><strong>{healthy ? 'Model is ready' : 'Training required'}</strong><p>{healthy ? `${status.classes} crop classes supported` : 'Connect labeled crop images to get started.'}</p></div></div><NavLink to="/about" className="nav-item about-nav" onClick={() => setOpen(false)}><Icon name="Heart" size={18} />About CropCare</NavLink><span className="sidebar-version">Made for growers, with care.</span></div>
    </aside>
    <main className="main-area"><header className="topbar"><button className="mobile-menu icon-button" onClick={() => setOpen(true)} aria-label="Open navigation"><Icon name="Menu" /></button><div className="breadcrumb"><span>CropCare AI</span><Icon name="ChevronRight" size={14} /><strong>{currentTitle}</strong></div><div className="topbar-right"><span className={`status-chip ${healthy ? 'status-ready' : 'status-pending'}`}><i />{healthy ? 'AI model online' : 'Model not trained'}</span><span className="avatar">CC</span></div></header><div className="page-content">{children}</div><footer className="mobile-footer">CropCare AI <span>·</span> Practical insights, healthier harvests.</footer></main>
  </div>
}
