import React, { useEffect, useState } from 'react'
import { Activity, Server, AlertCircle, Map, Download, FileText } from 'lucide-react'

export default function SystemHealth() {
  const [cameras, setCameras] = useState([])
  const [streamHealth, setStreamHealth] = useState({})
  const [loading, setLoading] = useState(true)
  const [healthError, setHealthError] = useState('')
  const [checkedAt, setCheckedAt] = useState(null)

  useEffect(() => {
    let active = true
    const refreshHealth = async () => {
      try {
        const [cameraResponse, healthResponse] = await Promise.all([
          fetch('/api/cameras'),
          fetch('/api/cameras/health'),
        ])
        if (!cameraResponse.ok || !healthResponse.ok) throw new Error('Health request failed')
        const [cameraData, healthData] = await Promise.all([
          cameraResponse.json(),
          healthResponse.json(),
        ])
        if (!active) return
        setCameras(Array.isArray(cameraData) ? cameraData : [])
        setStreamHealth(healthData.cameras || {})
        setCheckedAt(healthData.checked_at || new Date().toISOString())
        setHealthError('')
      } catch {
        if (active) setHealthError('Unable to retrieve live stream health. Status is not inferred from registry maintenance fields.')
      } finally {
        if (active) setLoading(false)
      }
    }

    refreshHealth()
    const interval = setInterval(refreshHealth, 5000)
    return () => {
      active = false
      clearInterval(interval)
    }
  }, [])

  const getCameraStatus = camera => streamHealth[camera.camera_id]?.status || 'Not monitored'
  const getStatusColor = status => ({
    Online: '#10b981',
    Offline: '#ef4444',
    Connecting: '#f59e0b',
    'Custom Feed': '#38bdf8',
    Paused: '#a1a1aa',
    Standby: '#a1a1aa',
    Idle: '#a1a1aa',
    'Not monitored': '#64748b',
  }[status] || '#64748b')
  const onlineCount = cameras.filter(camera => getCameraStatus(camera) === 'Online').length
  const offlineCount = cameras.filter(camera => getCameraStatus(camera) === 'Offline').length
  const unverifiedCount = cameras.length - onlineCount - offlineCount

  return (
    <div className="health-container">
      <div className="health-header">
        <h2><Activity size={22} className="text-green" /> System Health &amp; Gap Analysis</h2>
        <p className="subtitle">
          Stream status is based on frames observed by active camera workers, not registry maintenance labels.
        </p>
        <p className="health-meta-note">
          Online means a frame arrived within 8 seconds. Cameras without an active feed are shown as idle or not monitored, not assumed online.
          {checkedAt && ` Auto-refreshes every 5 seconds · Checked ${new Date(checkedAt).toLocaleTimeString()}.`}
        </p>
        {healthError && <p role="status" className="health-error-banner">{healthError}</p>}
      </div>

      <div className="health-kpi-grid">
        <div className="health-kpi-card">
          <h4><Server size={15} /> Total Registered Cameras</h4>
          <div className="health-kpi-val is-sky">{loading ? '-' : cameras.length}</div>
        </div>
        <div className="health-kpi-card is-online">
          <h4 className="is-online"><Activity size={15} /> Live Frames Confirmed</h4>
          <div className="health-kpi-val is-online">{loading ? '-' : onlineCount}</div>
        </div>
        <div className={`health-kpi-card ${offlineCount > 0 ? 'is-offline' : ''}`}>
          <h4 className={offlineCount > 0 ? 'is-offline' : ''}><AlertCircle size={15} /> Offline / No Signal</h4>
          <div className={`health-kpi-val ${offlineCount > 0 ? 'is-offline' : ''}`}>{loading ? '-' : offlineCount}</div>
        </div>
        <div className="health-kpi-card">
          <h4><AlertCircle size={15} /> Idle / Not Live-Verified</h4>
          <div className="health-kpi-val">{loading ? '-' : unverifiedCount}</div>
        </div>
      </div>

      <div className="health-reports-grid">
        <div className="health-report-card">
          <h3><Map size={18} className="text-orange" /> Gap Analysis Report</h3>
          <p>
            Calculates geographic coverage radius of all active cameras and identifies overlapping coverage and blind spots within high-priority city boundaries.
          </p>
          <button
            className="health-btn health-btn--orange"
            onClick={() => window.open('/api/reports/gap-analysis', '_blank')}
          >
            <Download size={15} /> Export Gap Analysis CSV
          </button>
        </div>

        <div className="health-report-card">
          <h3><FileText size={18} className="text-blue" /> Output Detections Report</h3>
          <p>
            Extracts the raw historical logs of all ANPR bounding box detections, timestamps, and confidence intervals across the entire state grid.
          </p>
          <button
            className="health-btn health-btn--blue"
            onClick={() => window.open('/api/reports/detections', '_blank')}
          >
            <Download size={15} /> Export Output Report CSV
          </button>
        </div>
      </div>

      <div className="health-table-card">
        <h3>Camera Stream Status</h3>
        <div className="table-responsive">
          <table className="health-table">
            <thead>
              <tr>
                <th>Camera ID</th>
                <th>Department</th>
                <th>Live Status</th>
                <th>Last Frame</th>
              </tr>
            </thead>
            <tbody>
              {cameras.map(cam => {
                const health = streamHealth[cam.camera_id] || {}
                const status = getCameraStatus(cam)
                const statusColor = getStatusColor(status)
                return (
                  <tr key={cam.camera_id}>
                    <td><code>{cam.camera_id}</code></td>
                    <td>{cam.department_owner || 'Police'}</td>
                    <td style={{ color: statusColor, fontWeight: 700 }}>{status}</td>
                    <td
                      className="health-last-frame"
                      title={health.last_frame_at ? new Date(health.last_frame_at).toLocaleString() : 'No frame has been observed'}
                    >
                      {health.last_frame_at ? `${health.frame_age_seconds ?? '—'}s ago` : 'No frame observed'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
