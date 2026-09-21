import React, { useState, useEffect } from 'react'
import { Video, Radio, Car, ChevronDown, ChevronUp, Navigation, Search, ShieldAlert, Gauge, RefreshCw } from 'lucide-react'

function VideoWall({ cameras = [], onSelectVehicle }) {
  const [selectedZone, setSelectedZone] = useState('ALL')
  const [cameraEvents, setCameraEvents] = useState({})
  const [expandedCam, setExpandedCam] = useState(null)
  const [filterSearch, setFilterSearch] = useState('')
  const [isRefreshing, setIsRefreshing] = useState(false)

  const zones = ['ALL', ...new Set(cameras.map(c => c.zone_id).filter(Boolean))]
  const filteredCameras = selectedZone === 'ALL'
    ? cameras
    : cameras.filter(c => c.zone_id === selectedZone)

  // Fetch passed vehicles for all visible cameras
  const fetchCameraEvents = async () => {
    const updates = {}
    await Promise.all(
      filteredCameras.map(async (cam) => {
        try {
          const res = await fetch(`/api/cameras/${cam.camera_id}/events?limit=15`)
          if (res.ok) {
            const data = await res.json()
            updates[cam.camera_id] = data
          }
        } catch (e) {
          // ignore error for individual cam
        }
      })
    )
    setCameraEvents(prev => ({ ...prev, ...updates }))
  }

  // Auto-refresh passed vehicles periodically so live traffic updates continuously
  useEffect(() => {
    fetchCameraEvents()
    const interval = setInterval(fetchCameraEvents, 4000)
    return () => clearInterval(interval)
  }, [selectedZone, cameras.length])

  const toggleCameraEvents = (cameraId) => {
    setExpandedCam(expandedCam === cameraId ? null : cameraId)
    setFilterSearch('')
  }

  const handleManualRefresh = async () => {
    setIsRefreshing(true)
    await fetchCameraEvents()
    setTimeout(() => setIsRefreshing(false), 400)
  }

  const formatRelativeTime = (isoString) => {
    if (!isoString) return 'Just now'
    try {
      const diffSec = Math.max(0, Math.floor((new Date() - new Date(isoString)) / 1000))
      if (diffSec < 5) return 'Just now'
      if (diffSec < 60) return `${diffSec}s ago`
      const diffMin = Math.floor(diffSec / 60)
      if (diffMin < 60) return `${diffMin}m ago`
      return new Date(isoString).toLocaleTimeString()
    } catch {
      return 'Recent'
    }
  }

  return (
    <div className="videowall-container">
      <div className="videowall-header">
        <div className="header-left">
          <h2><Video size={22} className="text-blue" /> Live Surveillance Feeds</h2>
          <span className="subtitle">Real HD CCTV video feeds with live vehicle tracking & plate recognition</span>
        </div>

        {/* Zone Selector & Refresh */}
        <div className="videowall-actions">
          <div className="zone-filters">
            <span>Zone:</span>
            {zones.map(z => (
              <button
                key={z}
                className={`btn-zone ${selectedZone === z ? 'active' : ''}`}
                onClick={() => setSelectedZone(z)}
              >
                {z}
              </button>
            ))}
          </div>

          <button
            className={`btn-refresh-grid ${isRefreshing ? 'animate-spin' : ''}`}
            onClick={handleManualRefresh}
            title="Refresh camera detections"
          >
            <RefreshCw size={14} />
          </button>
        </div>
      </div>

      <div className="video-grid">
        {filteredCameras.map(cam => {
          const events = cameraEvents[cam.camera_id] || []
          const isExpanded = expandedCam === cam.camera_id

          const filteredEvents = filterSearch.trim()
            ? events.filter(e =>
                e.plate_number?.toLowerCase().includes(filterSearch.toLowerCase()) ||
                e.vehicle_type?.toLowerCase().includes(filterSearch.toLowerCase()) ||
                e.vehicle_model?.toLowerCase().includes(filterSearch.toLowerCase())
              )
            : events

          return (
            <div key={cam.id || cam.camera_id} className={`camera-card ${isExpanded ? 'is-card-expanded' : ''}`}>
              <div className="camera-card-header">
                <div className="cam-title">
                  <Radio size={16} className="text-blue animate-pulse" />
                  <strong>{cam.name}</strong>
                </div>
                <span className="badge-zone">{cam.zone_id}</span>
              </div>

              {/* Real CCTV Video Viewport (MJPEG Stream of Real Traffic Footage) */}
              <div className="video-viewport">
                <img
                  src={`/api/cameras/${cam.camera_id}/live`}
                  alt={cam.name}
                  className="cctv-live-feed-img"
                  loading="lazy"
                />
                <div className="live-overlay">
                  <span className="live-dot"></span> LIVE • REAL CCTV FEED
                </div>
                <div className="hud-corner top-right">
                  <span>1080p • H.264</span>
                </div>
              </div>

              {/* Recently Passed License Plates Live Bar */}
              <div className="camera-live-plates-strip">
                <div className="strip-title">
                  <span className="live-dot-mini"></span>
                  <span>PASSED PLATES:</span>
                </div>
                <div className="strip-plates">
                  {events.length === 0 ? (
                    <span className="strip-empty">Scanning live traffic...</span>
                  ) : (
                    events.slice(0, 3).map((evt, idx) => (
                      <div
                        key={evt.event_id || idx}
                        className={`hsrp-mini-badge ${evt.is_threat ? 'threat' : ''}`}
                        onClick={() => onSelectVehicle && onSelectVehicle({ plate: evt.plate_number })}
                        title={`Click to track ${evt.plate_number} (${evt.vehicle_model || evt.vehicle_type} - ${evt.speed_kmh || 50} km/h)`}
                      >
                        <div className="hsrp-ind">IND</div>
                        <span className="hsrp-num">{evt.plate_number}</span>
                        {evt.is_threat && <span className="threat-marker">🚨</span>}
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* Camera Card Footer */}
              <div className="camera-card-footer">
                <div className="cam-meta">
                  <span className="meta-item">ID: <code>{cam.camera_id}</code></span>
                  <span className="meta-item text-green">● Active Stream</span>
                </div>

                <button
                  className={`btn-cam-events ${isExpanded ? 'active' : ''}`}
                  onClick={() => toggleCameraEvents(cam.camera_id)}
                  title="Check all vehicles passing this camera"
                >
                  <Car size={13} />
                  <span>Passed Vehicles ({events.length})</span>
                  {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </button>
              </div>

              {/* Expandable Passed Vehicles Inspector Drawer */}
              {isExpanded && (
                <div className="cam-events-drawer">
                  <div className="drawer-header">
                    <div className="drawer-title-group">
                      <Car size={15} className="text-blue" />
                      <strong>Vehicles Passed Camera {cam.camera_id.toUpperCase()}</strong>
                      <span className="counter-pill">{events.length} detected</span>
                    </div>

                    <div className="drawer-search-box">
                      <Search size={13} className="search-icon" />
                      <input
                        type="text"
                        placeholder="Filter plate or model..."
                        value={filterSearch}
                        onChange={(e) => setFilterSearch(e.target.value)}
                        className="input-drawer-search"
                      />
                    </div>
                  </div>

                  {filteredEvents.length === 0 ? (
                    <div className="drawer-empty">
                      <span>No matching vehicles found.</span>
                      <small>Vehicles detected on stream will appear here in real-time.</small>
                    </div>
                  ) : (
                    <div className="drawer-list">
                      {filteredEvents.map((evt, idx) => (
                        <div
                          key={evt.event_id || idx}
                          className={`drawer-item-card ${evt.is_threat ? 'item-threat' : ''}`}
                        >
                          {/* Authentic Indian License Plate Card */}
                          <div className={`hsrp-card ${evt.is_threat ? 'hsrp-threat' : ''}`}>
                            <div className="hsrp-flag">
                              <span className="ind-text">IND</span>
                            </div>
                            <div className="hsrp-code">{evt.plate_number}</div>
                          </div>

                          {/* Vehicle Specifications */}
                          <div className="vehicle-specs">
                            <div className="specs-top">
                              <strong className="vehicle-model">{evt.vehicle_model || evt.vehicle_type || 'Motor Vehicle'}</strong>
                              {evt.is_threat && (
                                <span className="threat-tag">
                                  <ShieldAlert size={12} /> WATCHLIST THREAT
                                </span>
                              )}
                            </div>
                            <div className="specs-bottom">
                              <span className="spec-item">
                                <Gauge size={12} /> {evt.speed_kmh || 52} km/h
                              </span>
                              <span className="spec-bullet">•</span>
                              <span className="spec-item conf-val">
                                {Math.round((evt.confidence || 0.98) * 100)}% OCR
                              </span>
                              <span className="spec-bullet">•</span>
                              <span className="spec-item time-val">
                                {formatRelativeTime(evt.detected_at)}
                              </span>
                            </div>
                          </div>

                          {/* 1-Click Track Vehicle Action */}
                          {onSelectVehicle && (
                            <button
                              className="btn-track-vehicle"
                              onClick={() => onSelectVehicle({ plate: evt.plate_number })}
                              title={`Track ${evt.plate_number} journey across Surat GIS map`}
                            >
                              <Navigation size={13} />
                              <span>Track Route</span>
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}

export default VideoWall
