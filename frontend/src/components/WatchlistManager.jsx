import React, { useState, useEffect } from 'react'
import { ShieldCheck, Plus, Trash2, AlertTriangle, CheckCircle, RefreshCw } from 'lucide-react'

function WatchlistManager({ onWatchlistUpdated }) {
  const [watchlist, setWatchlist] = useState([])
  const [plate, setPlate] = useState('')
  const [severity, setSeverity] = useState('HIGH')
  const [reason, setReason] = useState('')
  const [loading, setLoading] = useState(false)
  const [statusMsg, setStatusMsg] = useState(null)

  useEffect(() => {
    fetchWatchlist()
  }, [])

  const fetchWatchlist = async () => {
    try {
      const res = await fetch('/api/watchlist')
      if (res.ok) {
        const data = await res.json()
        setWatchlist(data)
      }
    } catch (err) {
      console.error('Failed to load watchlist:', err)
    }
  }

  const handleAdd = async (e) => {
    e.preventDefault()
    const cleanPlate = plate.replace(/[^a-zA-Z0-9]/g, '').toUpperCase()
    if (!cleanPlate) return

    setLoading(true)
    setStatusMsg(null)

    try {
      const res = await fetch('/api/watchlist', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          plate_number: cleanPlate,
          severity,
          reason: reason.trim() || 'Operator registered target',
          added_by: 'operator'
        })
      })

      if (res.ok) {
        setStatusMsg({ type: 'success', text: `Target [${cleanPlate}] added. An alert will trigger on its next live camera detection.` })
        setPlate('')
        setReason('')
        fetchWatchlist()
        if (onWatchlistUpdated) onWatchlistUpdated()
      } else {
        setStatusMsg({ type: 'error', text: 'Failed to add plate to watchlist.' })
      }
    } catch (err) {
      setStatusMsg({ type: 'error', text: 'Network error connecting to API.' })
    } finally {
      setLoading(false)
    }
  }

  const handleDelete = async (plateNumber) => {
    if (!window.confirm(`Remove target [${plateNumber}] from surveillance watchlist?`)) return

    try {
      const res = await fetch(`/api/watchlist/${encodeURIComponent(plateNumber)}`, {
        method: 'DELETE'
      })
      if (res.ok) {
        setStatusMsg({ type: 'success', text: `Target [${plateNumber}] cleared from watchlist.` })
        fetchWatchlist()
        if (onWatchlistUpdated) onWatchlistUpdated()
      }
    } catch (err) {
      console.error('Failed to remove plate:', err)
    }
  }

  return (
    <div className="watchlist-container">
      <div className="watchlist-grid-layout">
        {/* Form to Add Plate */}
        <div className="watchlist-card form-card">
          <div className="card-header">
            <h3><Plus size={18} className="text-blue" /> Add Target to Watchlist</h3>
            <span className="subtitle">Syncs instantly with Redis O(1) hot cache</span>
          </div>

          {statusMsg && (
            <div className={`status-alert ${statusMsg.type}`}>
              {statusMsg.type === 'success' ? <CheckCircle size={16} /> : <AlertTriangle size={16} />}
              <span>{statusMsg.text}</span>
            </div>
          )}

          <form onSubmit={handleAdd} className="watchlist-form">
            <div className="form-group">
              <label>License Plate Number *</label>
              <input
                type="text"
                className="input-field"
                placeholder="e.g. GJ01BB2735"
                value={plate}
                onChange={(e) => setPlate(e.target.value.toUpperCase())}
                required
              />
            </div>

            <div className="form-group">
              <label>Threat Severity Level</label>
              <select
                className="input-field select-field"
                value={severity}
                onChange={(e) => setSeverity(e.target.value)}
              >
                <option value="CRITICAL">🔴 CRITICAL (Immediate Intercept)</option>
                <option value="HIGH">🟠 HIGH (Track & Alert)</option>
                <option value="MEDIUM">🟡 MEDIUM (Surveillance Log)</option>
                <option value="LOW">🟢 LOW (Advisory)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Operational Reason / Case Reference</label>
              <textarea
                className="input-field textarea-field"
                rows="3"
                placeholder="e.g. Suspect in hit-and-run investigation; intercept upon sighting."
                value={reason}
                onChange={(e) => setReason(e.target.value)}
              />
            </div>

            <button type="submit" className="btn-submit" disabled={loading || !plate.trim()}>
              {loading ? 'Synchronizing...' : 'Add to Hot Watchlist'}
            </button>
          </form>
        </div>

        {/* Current Watchlist Table */}
        <div className="watchlist-card table-card">
          <div className="card-header flex-between">
            <div>
              <h3><ShieldCheck size={18} className="text-green" /> Active Watchlist Targets ({watchlist.length})</h3>
              <span className="subtitle">Monitored 24/7 across all grid video streams</span>
            </div>
            <button className="btn-refresh" onClick={fetchWatchlist} title="Refresh Watchlist">
              <RefreshCw size={15} />
            </button>
          </div>

          <div className="table-responsive">
            <table className="watchlist-table">
              <thead>
                <tr>
                  <th>Plate</th>
                  <th>Severity</th>
                  <th>Reason</th>
                  <th>Added Date</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {watchlist.length === 0 ? (
                  <tr>
                    <td colSpan="5" className="text-center py-4 text-muted">
                      No active targets in watchlist. Add a target using the form on the left.
                    </td>
                  </tr>
                ) : (
                  watchlist.map((item) => (
                    <tr key={item.id || item.plate_number}>
                      <td><span className="plate-pill">{item.plate_number}</span></td>
                      <td>
                        <span className={`severity-pill ${item.severity?.toLowerCase()}`}>
                          {item.severity}
                        </span>
                      </td>
                      <td className="reason-cell">{item.reason || 'N/A'}</td>
                      <td>{item.created_at ? new Date(item.created_at).toLocaleDateString() : 'N/A'}</td>
                      <td>
                        <button
                          className="btn-delete"
                          onClick={() => handleDelete(item.plate_number)}
                          title="Remove from watchlist"
                        >
                          <Trash2 size={15} />
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}

export default WatchlistManager
