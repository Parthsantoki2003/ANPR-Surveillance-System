import React, { useState } from 'react'
import { AlertCircle, AlertTriangle, ShieldAlert, CheckCircle2, Navigation, Clock } from 'lucide-react'

function AlertPanel({ alerts = [], onSelectVehicle }) {
  const [filterSeverity, setFilterSeverity] = useState('ALL')

  const filtered = filterSeverity === 'ALL'
    ? alerts
    : alerts.filter(a => (a.severity || 'LOW').toUpperCase() === filterSeverity)

  const getSeverityBadgeClass = (severity = 'LOW') => {
    switch (severity.toUpperCase()) {
      case 'CRITICAL': return 'badge-critical'
      case 'HIGH': return 'badge-high'
      case 'MEDIUM': return 'badge-medium'
      default: return 'badge-low'
    }
  }

  const getSeverityIcon = (severity = 'LOW') => {
    switch (severity.toUpperCase()) {
      case 'CRITICAL': return <ShieldAlert size={18} className="text-red" />
      case 'HIGH': return <AlertTriangle size={18} className="text-orange" />
      case 'MEDIUM': return <AlertCircle size={18} className="text-yellow" />
      default: return <CheckCircle2 size={18} className="text-green" />
    }
  }

  return (
    <div className="alert-panel-container">
      <div className="alert-panel-header">
        <div className="header-left">
          <h2><ShieldAlert size={22} className="text-red animate-pulse" /> Live Threat Alerts</h2>
          <span className="subtitle">Real-time Server-Sent Events (SSE) from LangGraph Supervisor</span>
        </div>

        {/* Severity Filter */}
        <div className="severity-filters">
          {['ALL', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].map(s => (
            <button
              key={s}
              className={`btn-filter ${filterSeverity === s ? 'active' : ''}`}
              onClick={() => setFilterSeverity(s)}
            >
              {s}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="empty-alerts">
          <CheckCircle2 size={48} className="text-green" />
          <p>No active alerts matching criteria</p>
          <small>The grid is actively monitoring traffic across all cameras.</small>
        </div>
      ) : (
        <div className="alerts-stream-list">
          {filtered.map((alert, idx) => {
            const severity = (alert.severity || 'LOW').toUpperCase()
            return (
              <div
                key={alert.id || `alert-${idx}`}
                className={`alert-card ${severity.toLowerCase()}`}
              >
                <div className="alert-card-header">
                  <div className="alert-badge-group">
                    {getSeverityIcon(severity)}
                    <span className={`severity-tag ${getSeverityBadgeClass(severity)}`}>
                      {severity}
                    </span>
                    <span className="plate-tag">{alert.plate_number}</span>
                    {alert.vehicle_type && (
                      <span className="vehicle-tag">{alert.vehicle_type}</span>
                    )}
                  </div>

                  <div className="alert-time">
                    <Clock size={14} />
                    <span>{alert.created_at ? new Date(alert.created_at).toLocaleTimeString() : 'Just now'}</span>
                  </div>
                </div>

                <p className="alert-message">{alert.message}</p>

                <div className="alert-card-footer">
                  <span className="camera-tag">Camera: <strong>{alert.camera_id}</strong></span>
                  <button
                    className="btn-track-route"
                    onClick={() => onSelectVehicle({ plate: alert.plate_number, isThreat: true })}
                  >
                    <Navigation size={14} /> Trace Route on Map &rarr;
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export default AlertPanel
