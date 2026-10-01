import React, { useState } from 'react'
import { Upload, Database, CheckCircle, AlertTriangle } from 'lucide-react'

export default function CameraRegistry() {
  const [file, setFile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)

  const handleUpload = async (e) => {
    e.preventDefault()
    if (!file) return

    setLoading(true)
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch('/api/registry/bulk-upload', {
        method: 'POST',
        body: formData
      })
      const data = await res.json()
      if (res.ok) {
        setResult({ type: 'success', msg: data.message, errors: data.errors })
      } else {
        setResult({ type: 'error', msg: data.detail || 'Upload failed' })
      }
    } catch (err) {
      setResult({ type: 'error', msg: 'Network error during upload' })
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="registry-container" style={{ padding: '20px', color: '#e2e8f0', height: '100%', overflowY: 'auto' }}>
      <h2 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><Database size={24} className="text-blue" /> Camera Registry & Onboarding (Model 1)</h2>
      <p style={{ color: '#94a3b8', marginBottom: '24px' }}>
        Foundational portal for bulk importing geographically dispersed CCTV cameras into the unified network.
      </p>

      <div style={{ background: '#1e293b', padding: '24px', borderRadius: '8px', border: '1px solid #334155' }}>
        <h3>Bulk CSV Upload</h3>
        <p style={{ fontSize: '14px', color: '#cbd5e1', marginBottom: '16px' }}>
          Upload a CSV containing: <code>camera_id, name, latitude, longitude, rtsp_url, department_owner, storage_type</code>
        </p>
        
        <form onSubmit={handleUpload} style={{ display: 'flex', gap: '16px', alignItems: 'center' }}>
          <input 
            type="file" 
            accept=".csv"
            onChange={(e) => setFile(e.target.files[0])}
            style={{ padding: '8px', background: '#0f172a', color: '#fff', borderRadius: '4px', border: '1px solid #475569' }}
          />
          <button 
            type="submit" 
            disabled={!file || loading}
            style={{
              padding: '8px 16px',
              background: '#2563eb',
              color: '#fff',
              border: 'none',
              borderRadius: '4px',
              cursor: loading || !file ? 'not-allowed' : 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: '8px'
            }}
          >
            <Upload size={16} /> {loading ? 'Uploading...' : 'Onboard Cameras'}
          </button>
        </form>

        {result && (
          <div style={{
            marginTop: '20px',
            padding: '16px',
            borderRadius: '6px',
            background: result.type === 'success' ? 'rgba(16, 185, 129, 0.1)' : 'rgba(239, 68, 68, 0.1)',
            border: `1px solid ${result.type === 'success' ? '#10b981' : '#ef4444'}`
          }}>
            <h4 style={{ display: 'flex', alignItems: 'center', gap: '8px', color: result.type === 'success' ? '#34d399' : '#f87171' }}>
              {result.type === 'success' ? <CheckCircle size={18}/> : <AlertTriangle size={18}/>}
              {result.msg}
            </h4>
            {result.errors && result.errors.length > 0 && (
              <ul style={{ marginTop: '10px', fontSize: '13px', color: '#fca5a5' }}>
                {result.errors.map((err, i) => <li key={i}>{err}</li>)}
              </ul>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
