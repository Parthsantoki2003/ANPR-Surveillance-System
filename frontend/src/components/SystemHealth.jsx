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
    <div style={{ padding: '20px', color: '#e2e8f0', height: '100%', overflowY: 'auto' }}>
      <h2 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><Activity size={24} className="text-green" /> System Health & Gap Analysis</h2>
      <p style={{ color: '#94a3b8', marginBottom: '8px' }}>
        Stream status is based on frames observed by active camera workers, not registry maintenance labels.
      </p>
      <p style={{ color: '#64748b', fontSize: '12px', margin: '0 0 24px' }}>
        Online means a frame arrived within 8 seconds. Cameras without an active feed are shown as idle or not monitored, not assumed online.
        {checkedAt && ` Auto-refreshes every 5 seconds · Checked ${new Date(checkedAt).toLocaleTimeString()}.`}
      </p>
      {healthError && <p role="status" style={{ color: '#fca5a5', margin: '0 0 16px' }}>{healthError}</p>}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '20px', marginBottom: '30px' }}>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: '1px solid #334155' }}>
          <h4 style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '6px' }}><Server size={16}/> Total Registered Cameras</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: '#38bdf8' }}>{loading ? '-' : cameras.length}</h1>
        </div>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: '1px solid #10b981' }}>
          <h4 style={{ color: '#10b981', display: 'flex', alignItems: 'center', gap: '6px' }}><Activity size={16}/> Live Frames Confirmed</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: '#10b981' }}>{loading ? '-' : onlineCount}</h1>
        </div>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: offlineCount > 0 ? '1px solid #ef4444' : '1px solid #334155' }}>
          <h4 style={{ color: offlineCount > 0 ? '#ef4444' : '#94a3b8', display: 'flex', alignItems: 'center', gap: '6px' }}><AlertCircle size={16}/> Offline / No Signal</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: offlineCount > 0 ? '#ef4444' : '#94a3b8' }}>{loading ? '-' : offlineCount}</h1>
        </div>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: '1px solid #334155' }}>
          <h4 style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '6px' }}><AlertCircle size={16}/> Idle / Not Live-Verified</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: '#94a3b8' }}>{loading ? '-' : unverifiedCount}</h1>
        </div>
      </div>

      <div style={{ display: 'flex', gap: '20px', marginBottom: '20px' }}>
        <div style={{ flex: 1, background: '#1e293b', padding: '24px', borderRadius: '8px', border: '1px solid #334155' }}>
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><Map size={20} className="text-orange" /> Gap Analysis Report</h3>
          <p style={{ fontSize: '14px', color: '#cbd5e1', marginBottom: '16px' }}>
            Calculates geographic coverage radius of all active cameras and identifies overlapping coverage and blind spots within high-priority city boundaries.
          </p>
          <button 
            style={{
              padding: '8px 16px',
              background: '#ea580c',
              color: '#fff',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: '8px'
            }}
            onClick={() => window.open('/api/reports/gap-analysis', '_blank')}
          >
            <Download size={16} /> Export Gap Analysis CSV
          </button>
        </div>

        <div style={{ flex: 1, background: '#1e293b', padding: '24px', borderRadius: '8px', border: '1px solid #334155' }}>
          <h3 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><FileText size={20} className="text-blue" /> Output Detections Report</h3>
          <p style={{ fontSize: '14px', color: '#cbd5e1', marginBottom: '16px' }}>
            Extracts the raw historical logs of all ANPR bounding box detections, timestamps, and confidence intervals across the entire state grid.
          </p>
          <button 
            style={{
              padding: '8px 16px',
              background: '#2563eb',
              color: '#fff',
              border: 'none',
              borderRadius: '4px',
              cursor: 'pointer',
              display: 'flex',
              alignItems: 'center',
              gap: '8px'
            }}
            onClick={() => window.open('/api/reports/detections', '_blank')}
          >
            <Download size={16} /> Export Output Report CSV
          </button>
        </div>
      </div>

      <div style={{ background: '#1e293b', padding: '24px', borderRadius: '8px', border: '1px solid #334155' }}>
        <h3>Camera Stream Status</h3>
        <table style={{ width: '100%', textAlign: 'left', borderCollapse: 'collapse', marginTop: '16px' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid #475569', color: '#94a3b8' }}>
              <th style={{ padding: '8px' }}>Camera ID</th>
              <th style={{ padding: '8px' }}>Name</th>
              <th style={{ padding: '8px' }}>Department</th>
              <th style={{ padding: '8px' }}>Live Status</th>
              <th style={{ padding: '8px' }}>Last Frame</th>
            </tr>
          </thead>
          <tbody>
            {cameras.map(cam => {
              const health = streamHealth[cam.camera_id] || {}
              const status = getCameraStatus(cam)
              const statusColor = getStatusColor(status)
              return (
                <tr key={cam.camera_id} style={{ borderBottom: '1px solid #334155' }}>
                  <td style={{ padding: '8px' }}><code>{cam.camera_id}</code></td>
                  <td style={{ padding: '8px' }}>{cam.name}</td>
                  <td style={{ padding: '8px' }}>{cam.department_owner || 'Police'}</td>
                  <td style={{ padding: '8px', color: statusColor, fontWeight: 700 }}>{status}</td>
                  <td
                    style={{ padding: '8px', color: '#94a3b8' }}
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
  )
}
