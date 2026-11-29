import { useRef, useState } from 'react'
import { Activity, ArrowRight, Check, ChevronRight, CircleAlert, FileImage, Leaf, LoaderCircle, RotateCcw, ShieldCheck, Sparkles, Upload, X } from 'lucide-react'
import { API_BASE } from '../data.js'

const ALLOWED = ['image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/tiff']
const MAX_SIZE = 10 * 1024 * 1024

export default function Detection({ status, refreshHistory }) {
  const inputRef = useRef(null)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)

  function clear() { if (preview) URL.revokeObjectURL(preview); setFile(null); setPreview(''); setResult(null); setError(''); if (inputRef.current) inputRef.current.value = '' }
  function choose(selected) {
    setError(''); setResult(null)
    if (!selected) return
    if (!ALLOWED.includes(selected.type)) { setError('Please choose a JPEG, PNG, WebP, BMP or TIFF image.'); return }
    if (selected.size > MAX_SIZE) { setError('That image is over the 10 MB limit. Try a smaller photo.'); return }
    if (preview) URL.revokeObjectURL(preview)
    setFile(selected); setPreview(URL.createObjectURL(selected))
  }
  async function submit(event) {
    event.preventDefault()
    if (!file || busy) return
    setBusy(true); setError(''); setResult(null)
    try {
      const form = new FormData(); form.append('file', file)
      const response = await fetch(`${API_BASE}/api/predict`, { method: 'POST', body: form })
      const body = await response.json().catch(() => ({}))
      if (!response.ok) throw new Error(body.detail || 'We could not analyze this image right now.')
      setResult(body); refreshHistory?.()
    } catch (reason) { setError(reason.message || 'The API is unavailable. Check that the Python backend is running, then try again.') }
    finally { setBusy(false) }
  }
  const top = result?.probabilities?.slice(0, 5) || []
  return <>
    <div className="page-heading"><div><div className="eyebrow"><span className="eyebrow-line"/> IMAGE-BASED CROP HEALTH</div><h1>A closer look at <em>your leaf.</em></h1><p>Upload one clear plant image for a model-assisted first look. Your image is processed locally by the Python API.</p></div><div className={`heading-status ${status?.ready ? 'heading-status-ready' : ''}`}><span/><span><strong>{status?.ready ? 'Ready for an image' : 'Training needed'}</strong><small>{status?.ready ? `${status.classes} learned classes` : 'Train a real model before detection'}</small></span></div></div>
    {!status?.ready && <div className="notice notice-warn"><CircleAlert size={19}/><div><strong>Detection is unavailable until the model is trained.</strong><p>No placeholder results are generated. Add a labeled dataset, follow the training instructions, and restart the backend.</p></div></div>}
    <form className="detection-layout" onSubmit={submit}>
      <section className="upload-card"><div className="card-kicker"><span>01</span> ADD YOUR IMAGE</div>
        {!preview ? <button type="button" className={`dropzone ${dragging ? 'dropzone-dragging' : ''}`} onClick={() => inputRef.current?.click()} onDragOver={e => {e.preventDefault();setDragging(true)}} onDragLeave={() => setDragging(false)} onDrop={e => {e.preventDefault();setDragging(false);choose(e.dataTransfer.files?.[0])}}><span className="upload-icon"><Upload size={22}/></span><strong>Drop a leaf image here</strong><span>or <u>browse files</u> on your device</span><small>JPEG, PNG, WebP · Up to 10 MB</small></button> : <div className="image-preview-wrap"><img src={preview} alt="Your selected plant image preview" className="image-preview"/><div className="preview-filename"><span><FileImage size={15}/>{file?.name}</span><button type="button" className="preview-remove" aria-label="Remove image" onClick={clear}><X size={15}/></button></div></div>}
        <input ref={inputRef} type="file" className="visually-hidden" accept="image/jpeg,image/png,image/webp,image/bmp,image/tiff" onChange={e => choose(e.target.files?.[0])}/>
        {error && <div className="inline-error" role="alert"><CircleAlert size={16}/>{error}<button type="button" onClick={() => setError('')} aria-label="Dismiss error"><X size={14}/></button></div>}
        {preview && !result && <div className="upload-actions"><button type="button" className="button button-outline" onClick={clear}><RotateCcw size={15}/> Change image</button><button className="button button-green" type="submit" disabled={busy || !status?.ready}>{busy ? <><LoaderCircle size={17} className="spin"/> Looking closely…</> : <>Analyze image <ArrowRight size={16}/></>}</button></div>}
        {busy && <div className="processing-note"><span className="pulse-dot"/> Processing on your Python API · Image resize 224 × 224 px</div>}
        {!preview && <div className="upload-tip"><Sparkles size={15}/><p><strong>For a helpful photo</strong> Use natural light, focus on one leaf, and keep the camera steady.</p></div>}
      </section>
      <aside className="guide-rail"><div className="rail-heading"><span className="rail-icon"><ShieldCheck size={17}/></span><div><strong>Your image, with care</strong><small>A transparent, responsible workflow</small></div></div><div className="rail-point"><span><Check size={13}/></span><p><strong>No made-up results</strong>Predictions only run after a model has been trained.</p></div><div className="rail-point"><span><Check size={13}/></span><p><strong>Locally processed</strong>Images are not sent to a third-party diagnosis service.</p></div><div className="rail-point"><span><Check size={13}/></span><p><strong>Not a final diagnosis</strong>Use local expertise to confirm important decisions.</p></div><div className="rail-separator"/><div className="rail-meta"><span>FILE SIZE LIMIT <strong>10 MB</strong></span><span>IMAGE FORMAT <strong>RGB · 224 PX</strong></span></div></aside>
    </form>
    {result && <section className="result-card" aria-live="polite"><div className="result-head"><div className="card-kicker"><span>02</span> IMAGE-BASED MODEL RESULT</div><button type="button" className="result-dismiss" onClick={() => setResult(null)}><X size={15}/> Dismiss</button></div><div className="result-main"><div className="result-badge"><Leaf size={20}/></div><div className="result-label"><span>MOST LIKELY TRAINING CLASS</span><h2>{result.prediction?.condition || result.predicted_class}</h2><p>{result.prediction?.description}</p></div><div className="confidence-ring" style={{'--confidence': `${Number(result.confidence * 100).toFixed(0)}%`}}><strong>{(result.confidence * 100).toFixed(0)}<small>%</small></strong><span>confidence</span></div></div><div className="result-lower"><div className="probability-panel"><h3><Activity size={16}/> Class probabilities</h3>{top.map(item => <div className="prob-row" key={item.class_name}><span>{item.class_name.replaceAll('_', ' ')}</span><div className="prob-track"><i style={{width: `${Math.max(0, item.probability * 100)}%`}}/></div><strong>{(item.probability * 100).toFixed(1)}%</strong></div>)}</div><div className="guidance-panel"><span className="guidance-label"><Sparkles size={14}/> GENERAL NEXT STEPS</span><ul>{(result.prediction?.guidance || []).map(step => <li key={step}>{step}</li>)}</ul><span className="source-note">{result.prediction?.reference_status || 'General guidance only; confirm locally.'}</span></div></div><div className="disclaimer-row"><ShieldCheck size={15}/><span>This is a model output, not a confirmed diagnosis. Training data, photo quality, and field conditions affect reliability.</span><button className="button button-outline result-retry" onClick={clear}><RotateCcw size={14}/> Check another</button></div></section>}
    <div className="detection-footnote"><ShieldCheck size={15}/> Plant health varies by place, season, and growing conditions. When a crop decision matters, contact your local extension service.</div>
  </>
}
