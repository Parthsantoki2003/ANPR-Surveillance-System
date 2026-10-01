import React, { useEffect, useState } from 'react'
import { Activity, Server, AlertCircle, Map, Download, FileText } from 'lucide-react'

export default function SystemHealth() {
  const [cameras, setCameras] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/cameras')
      .then(res => res.json())
      .then(data => {
        setCameras(data)
        setLoading(false)
      })
      .catch(() => setLoading(false))
  }, [])

  const onlineCount = cameras.filter(c => c.maintenance_status === 'Online').length
  const offlineCount = cameras.length - onlineCount

  return (
    <div style={{ padding: '20px', color: '#e2e8f0', height: '100%', overflowY: 'auto' }}>
      <h2 style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><Activity size={24} className="text-green" /> System Health & Gap Analysis</h2>
      <p style={{ color: '#94a3b8', marginBottom: '24px' }}>
        Live monitoring of camera health, offline anomalies, and coverage blind-spot analytics.
      </p>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', gap: '20px', marginBottom: '30px' }}>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: '1px solid #334155' }}>
          <h4 style={{ color: '#94a3b8', display: 'flex', alignItems: 'center', gap: '6px' }}><Server size={16}/> Total Registered Cameras</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: '#38bdf8' }}>{loading ? '-' : cameras.length}</h1>
        </div>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: '1px solid #10b981' }}>
          <h4 style={{ color: '#10b981', display: 'flex', alignItems: 'center', gap: '6px' }}><Activity size={16}/> Active & Online</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: '#10b981' }}>{loading ? '-' : onlineCount}</h1>
        </div>
        <div style={{ background: '#1e293b', padding: '20px', borderRadius: '8px', border: offlineCount > 0 ? '1px solid #ef4444' : '1px solid #334155' }}>
          <h4 style={{ color: offlineCount > 0 ? '#ef4444' : '#94a3b8', display: 'flex', alignItems: 'center', gap: '6px' }}><AlertCircle size={16}/> Offline or Degraded</h4>
          <h1 style={{ margin: '10px 0 0 0', fontSize: '36px', color: offlineCount > 0 ? '#ef4444' : '#94a3b8' }}>{loading ? '-' : offlineCount}</h1>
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
        <h3>Camera Maintenance Log</h3>
        <table style={{ width: '100%', textAlign: 'left', borderCollapse: 'collapse', marginTop: '16px' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid #475569', color: '#94a3b8' }}>
              <th style={{ padding: '8px' }}>Camera ID</th>
              <th style={{ padding: '8px' }}>Name</th>
              <th style={{ padding: '8px' }}>Department</th>
              <th style={{ padding: '8px' }}>Status</th>
            </tr>
          </thead>
          <tbody>
            {cameras.map(cam => (
              <tr key={cam.camera_id} style={{ borderBottom: '1px solid #334155' }}>
                <td style={{ padding: '8px' }}><code>{cam.camera_id}</code></td>
                <td style={{ padding: '8px' }}>{cam.name}</td>
                <td style={{ padding: '8px' }}>{cam.department_owner || 'Police'}</td>
                <td style={{ padding: '8px', color: cam.maintenance_status === 'Online' ? '#10b981' : '#ef4444' }}>
                  {cam.maintenance_status || 'Online'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
