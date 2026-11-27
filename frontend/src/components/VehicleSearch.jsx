import React, { useState, useEffect } from 'react'
import { Search, MapPin, Calendar, Activity, Navigation, AlertCircle, Radio, Car } from 'lucide-react'

function VehicleSearch({ onSearch }) {
  const [queryPlate, setQueryPlate] = useState('')
  const [vehicleData, setVehicleData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [realPlates, setRealPlates] = useState([])

  // Dynamically query real plates detected across the grid
  const fetchRecentDetections = async () => {
    try {
      const res = await fetch('/api/events?limit=30')
      if (res.ok) {
        const data = await res.json()
        if (Array.isArray(data)) {
          const unique = Array.from(
            new Set(data.map(d => d.plate_number).filter(Boolean))
          ).slice(0, 8)
          setRealPlates(unique)
        }
      }
    } catch (e) {
      // ignore
    }
  }

  useEffect(() => {
    fetchRecentDetections()
    const interval = setInterval(fetchRecentDetections, 5000)
    return () => clearInterval(interval)
  }, [])

  const handleSearch = async (e) => {
    if (e) e.preventDefault()
    const cleanPlate = queryPlate.trim().toUpperCase()
    if (!cleanPlate) return

    setLoading(true)
    setError(null)
    setVehicleData(null)

    try {
      const res = await fetch(`/api/vehicle/${encodeURIComponent(cleanPlate)}`)
      if (res.ok) {
        const data = await res.json()
        setVehicleData(data)
      } else if (res.status === 404) {
        setError(`No sightings found for plate '${cleanPlate}' in grid history.`)
      } else {
        setError('Failed to retrieve vehicle data from API.')
      }
    } catch (err) {
      setError('Network connection error while querying vehicle sightings.')
    } finally {
      setLoading(false)
    }
  }

  const quickSearch = (plate) => {
    setQueryPlate(plate)
    setTimeout(() => {
      fetch(`/api/vehicle/${encodeURIComponent(plate)}`)
        .then(r => r.ok ? r.json() : null)
        .then(d => {
          if (d) setVehicleData(d)
        })
    }, 100)
  }

  return (
    <div className="search-container">
      <div className="search-box-card">
        <h2><Search size={22} className="text-blue" /> Search Vehicle by Plate</h2>
        <p className="subtitle">Search verified license plates across Gujarat CCTV Surveillance Grid to reconstruct routes and transit history.</p>

        <form onSubmit={handleSearch} className="search-form">
          <input
            type="text"
            className="search-input"
            placeholder="Enter license plate (e.g. GJ10OI2375, GJ11CH3274)"
            value={queryPlate}
            onChange={(e) => setQueryPlate(e.target.value.toUpperCase())}
          />
          <button type="submit" className="btn-search" disabled={loading || !queryPlate.trim()}>
            {loading ? 'Searching Grid...' : 'Search Vehicle'}
          </button>
        </form>

        <div className="quick-tags">
          <span style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <Radio size={12} className="text-green animate-pulse" />
            Live Grid Detections:
          </span>
          {realPlates.length === 0 ? (
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Scanning live CCTV streams for vehicles...</span>
          ) : (
            realPlates.map(p => (
              <button key={p} className="btn-quick-tag" onClick={() => quickSearch(p)}>
                <Car size={11} /> {p}
              </button>
            ))
          )}
        </div>
      </div>

      {error && (
        <div className="search-error-card">
          <AlertCircle size={20} className="text-red" />
          <span>{error}</span>
        </div>
      )}

      {vehicleData && (
        <div className="search-result-card">
          <div className="result-header">
            <div>
              <h3>Vehicle Profile: <span className="plate-pill">{vehicleData.plate_number}</span></h3>
              <p className="subtitle">Recorded across {vehicleData.sighting_count} camera sightings</p>
            </div>
            <button
              className="btn-primary"
              onClick={() => onSearch({ plate: vehicleData.plate_number })}
            >
              <Navigation size={16} /> Plot Route on GIS Map
            </button>
          </div>

          <div className="stats-grid">
            <div className="stat-box">
              <span className="stat-label"><Activity size={14} /> Sightings</span>
              <span className="stat-value">{vehicleData.sighting_count}</span>
            </div>
            <div className="stat-box">
              <span className="stat-label"><MapPin size={14} /> Coordinates</span>
              <span className="stat-value">{vehicleData.coordinates?.length || 0} Points</span>
            </div>
            <div className="stat-box">
              <span className="stat-label"><Calendar size={14} /> First Sighting</span>
              <span className="stat-sub">
                {vehicleData.first_sighting ? new Date(vehicleData.first_sighting).toLocaleString() : 'N/A'}
              </span>
            </div>
            <div className="stat-box">
              <span className="stat-label"><Calendar size={14} /> Last Sighting</span>
              <span className="stat-sub">
                {vehicleData.last_sighting ? new Date(vehicleData.last_sighting).toLocaleString() : 'N/A'}
              </span>
            </div>
          </div>

          {/* Sighting Timeline Table */}
          <div className="timeline-section">
            <h4>Transit Sighting Timeline</h4>
            <div className="table-responsive">
              <table className="timeline-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Camera Endpoint</th>
                    <th>Coordinates</th>
                    <th>Presentation Timestamp (PTS)</th>
                    <th>Detection Time</th>
                  </tr>
                </thead>
                <tbody>
                  {(vehicleData.camera_sequence || []).map((hop, i) => (
                    <tr key={i}>
                      <td><span className="hop-badge">{i + 1}</span></td>
                      <td><strong>{(hop.camera_id || 'CAM').toUpperCase()}</strong></td>
                      <td><code>{hop.latitude?.toFixed(4)}, {hop.longitude?.toFixed(4)}</code></td>
                      <td><code>{hop.pts_ms || 0} ms</code></td>
                      <td>{hop.detected_at ? new Date(hop.detected_at).toLocaleTimeString() : 'N/A'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default VehicleSearch
