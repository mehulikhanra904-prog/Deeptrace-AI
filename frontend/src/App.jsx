import React, { useRef, useState } from 'react';
import { ShieldCheck, UploadCloud, FileVideo, FileAudio, Image as ImageIcon, ScanSearch, AlertTriangle, CheckCircle2, Activity, LockKeyhole } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';
const pretty = (s) => s.replaceAll('_',' ');

export default function App() {
  const input = useRef(null);
  const [file,setFile] = useState(null);
  const [drag,setDrag] = useState(false);
  const [loading,setLoading] = useState(false);
  const [result,setResult] = useState(null);
  const [error,setError] = useState('');

  function choose(f) {
    if (!f) return;
    setFile(f); setResult(null); setError('');
  }
  async function analyse() {
    if (!file) return;
    setLoading(true); setError(''); setResult(null);
    const form = new FormData(); form.append('file',file);
    try {
      const res = await fetch(`${API}/api/analyze`,{method:'POST',body:form});
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || 'Analysis failed');
      setResult(body);
    } catch(e) { setError(e.message || 'Could not connect to API.'); }
    finally { setLoading(false); }
  }
  const icon = file?.type.startsWith('video') ? <FileVideo/> : file?.type.startsWith('audio') ? <FileAudio/> : <ImageIcon/>;

  return <div className="app">
    <header className="topbar"><div className="brand"><div className="brandmark"><ShieldCheck size={22}/></div><span>DEEPTRACE<span className="accent"> AI</span></span></div><div className="top-right"><span className="live-dot"/> FORENSIC LAB <span className="version">MVP 0.1</span></div></header>
    <main>
      <section className="hero"><div className="eyebrow"><span/> MULTIMODAL MEDIA INTELLIGENCE</div><h1>Trust what you see.<br/><em>Verify what you hear.</em></h1><p className="sub">Inspect digital media for technical anomalies and evidence signals.<br/>One workspace for image, video and audio review.</p></section>
      <section className="workspace">
        <div className="section-title"><div><span className="step">01</span><h2>Submit media</h2></div><span className="formats">JPG · PNG · MP4 · WAV · MP3 · MOV</span></div>
        <div className={`dropzone ${drag?'drag':''}`} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);choose(e.dataTransfer.files[0])}} onClick={()=>input.current.click()}>
          <input ref={input} type="file" hidden accept=".jpg,.jpeg,.png,.webp,.mp4,.mov,.avi,.mkv,.wav,.mp3,.m4a,.flac" onChange={e=>choose(e.target.files[0])}/>
          <div className="upload-icon"><UploadCloud size={27}/></div><h3>{file ? file.name : 'Drop your media file here'}</h3><p>{file ? `${(file.size/1024/1024).toFixed(2)} MB · Click to replace` : 'or click to browse your device'}</p><span className="limit">MAX FILE SIZE 100 MB</span>
        </div>
        {file && <div className="selected">{icon}<div><b>{file.name}</b><small>{file.type || 'Media file'} · {(file.size/1024/1024).toFixed(2)} MB</small></div><button className="text-btn" onClick={()=>{setFile(null);setResult(null)}}>Remove</button></div>}
        <button className="analyse" disabled={!file || loading} onClick={analyse}>{loading ? <><span className="spinner"/> Analysing media...</> : <><ScanSearch size={18}/> Run forensic analysis</>}</button>
        {error && <div className="error"><AlertTriangle size={17}/>{error}</div>}
      </section>
      {result && <section className="results">
        <div className="section-title"><div><span className="step">02</span><h2>Analysis report</h2></div><span className="report-id">TRACE ID · {result.id}</span></div>
        <div className="summary">
          <div className="score"><strong>{result.review_priority}</strong><span>/ 100</span><small>REVIEW PRIORITY</small></div>
          <div className="summary-copy"><div className="status"><Activity size={15}/>{pretty(result.status)}</div><h3>{result.verdict}</h3><p>{result.disclaimer}</p></div>
        </div>
        <div className="signals-head"><h3>Observed signals</h3><span>{result.signals.length} CHECKS</span></div>
        <div className="signals">{result.signals.map((s,i)=><div className="signal" key={i}><div className="signal-top"><b>{s.name}</b><span>{Math.round(s.score*100)} / 100</span></div><div className="bar"><i style={{width:`${s.score*100}%`}}/></div><p>{s.explanation}</p><small>{s.observed}</small></div>)}</div>
        <div className="next"><h3>Recommended next steps</h3>{result.next_steps.map((s,i)=><p key={i}><CheckCircle2 size={16}/>{s}</p>)}</div>
        <div className="hash"><LockKeyhole size={15}/><span>SHA-256</span><code>{result.sha256}</code></div>
      </section>}
      <section className="disclaimer"><AlertTriangle size={17}/><p><b>Research prototype, not an authenticity certificate.</b> Heuristic signals can be triggered by ordinary compression, editing or recording conditions. A low score does not prove media is genuine; a high score does not prove it is fake. Always verify provenance and use validated models plus human review.</p></section>
    </main>
    <footer><span>DEEPTRACE AI © 2026</span><span>BUILT FOR RESPONSIBLE MEDIA FORENSICS</span></footer>
  </div>;
}
