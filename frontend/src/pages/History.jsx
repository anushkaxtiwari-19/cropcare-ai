import { useEffect, useState } from 'react'
import { Activity, AlertCircle, ArrowRight, Clock3, FileImage, LoaderCircle, RotateCcw, ShieldCheck, Trash2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import { API_BASE } from '../data.js'

export default function History({ refreshKey }) {
  const [items, setItems] = useState([]); const [busy, setBusy] = useState(true); const [err, setErr] = useState('')
  async function load() { setBusy(true); setErr(''); try { const response = await fetch(`${API_BASE}/api/history`); if (!response.ok) throw new Error('Prediction history is not available.'); const body = await response.json(); setItems(body.items || []) } catch (e) { setErr(e.message) } finally { setBusy(false) } }
  useEffect(() => { load() }, [refreshKey])
  async function remove(id) { try { await fetch(`${API_BASE}/api/history/${id}`, {method:'DELETE'}); await load() } catch {setErr('Could not remove this item.')} }
  async function clear() { if (!window.confirm('Clear all saved prediction records?')) return; try { await fetch(`${API_BASE}/api/history`, {method:'DELETE'}); await load() } catch {setErr('Could not clear your history.')} }
  return <>
    <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> SAVED ON THIS DEVICE</div><h1>Keep track of <em>what you’ve seen.</em></h1><p>Your recent model checks, saved in a small local SQLite database by the Python API.</p></div>{items.length > 0 && <button className="button button-outline refresh-button clear-history" onClick={clear}><Trash2 size={15}/> Clear history</button>}</div>
    {err && <div className="notice notice-warn"><AlertCircle size={17}/>{err}</div>}
    <section className="history-panel"><div className="table-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> RECENT PREDICTIONS</div><h2>{items.length} <em>{items.length === 1 ? 'check' : 'checks'}</em></h2></div><span className="history-local"><ShieldCheck size={15}/> Private · local</span></div>
      {busy ? <div className="empty-state"><LoaderCircle className="spin"/> Loading prediction history…</div> : items.length ? <div className="history-list">{items.map(item=><article className="history-row" key={item.id}><span className="history-image-icon"><FileImage size={19}/></span><div className="history-file"><strong>{item.filename}</strong><small><Clock3 size={12}/>{new Date(item.created_at).toLocaleString()}</small></div><div className="history-prediction"><span>PREDICTED CLASS</span><strong>{item.predicted_class.replaceAll('_',' ')}</strong></div><div className="history-confidence"><span>CONFIDENCE</span><strong>{(item.confidence*100).toFixed(1)}%</strong></div><button className="icon-button history-delete" aria-label={`Delete ${item.filename} from history`} onClick={()=>remove(item.id)}><Trash2 size={15}/></button></article>)}</div> : <div className="empty-state history-empty"><span className="empty-history-icon"><Clock3 size={25}/></span><strong>No predictions saved yet</strong><p>Once your model has been trained, a successful image check will appear here.</p><Link className="button button-green" to="/detect">Go to detection <ArrowRight size={15}/></Link></div>}
    </section>
    <div className="notice notice-neutral"><ShieldCheck size={17}/><p><strong>Local storage, local control.</strong> History contains filenames and prediction probabilities, not the original image itself. Clear records anytime.</p></div>
  </>
}
