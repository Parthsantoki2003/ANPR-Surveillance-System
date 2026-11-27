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
    <div className="registry-container">
      <div className="registry-header">
        <h2><Database size={22} className="text-blue" /> Camera Registry &amp; Onboarding (Model 1)</h2>
        <p className="subtitle">
          Foundational portal for bulk importing geographically dispersed CCTV cameras into the unified network.
        </p>
      </div>

      <div className="registry-card">
        <h3>Bulk CSV Upload</h3>
        <p className="registry-desc">
          Upload a CSV containing: <code>camera_id, name, latitude, longitude, rtsp_url, department_owner, storage_type</code>
        </p>

        <form onSubmit={handleUpload} className="registry-form">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => setFile(e.target.files[0])}
            className="registry-file-input"
          />
          <button
            type="submit"
            disabled={!file || loading}
            className="registry-submit-btn"
          >
            <Upload size={16} /> {loading ? 'Uploading...' : 'Onboard Cameras'}
          </button>
        </form>

        {result && (
          <div className={`registry-result ${result.type === 'success' ? 'is-success' : 'is-error'}`}>
            <h4>
              {result.type === 'success' ? <CheckCircle size={18} /> : <AlertTriangle size={18} />}
              {result.msg}
            </h4>
            {result.errors && result.errors.length > 0 && (
              <ul className="registry-error-list">
                {result.errors.map((err, i) => <li key={i}>{err}</li>)}
              </ul>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
