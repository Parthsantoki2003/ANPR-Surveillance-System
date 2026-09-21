import React, { useState, useEffect } from 'react'
import { Video, Radio, ExternalLink, Car, Eye, ChevronDown, ChevronUp, Navigation } from 'lucide-react'

function VideoWall({ cameras = [], onSelectVehicle }) {
  const [selectedZone, setSelectedZone] = useState('ALL')
  const [cameraEvents, setCameraEvents] = useState({})
  const [expandedCam, setExpandedCam] = useState(null)

  const zones = ['ALL', ...new Set(cameras.map(c => c.zone_id).filter(Boolean))]
  const filteredCameras = selectedZone === 'ALL'
    ? cameras
    : cameras.filter(c => c.zone_id === selectedZone)

  const toggleCameraEvents = async (cameraId) => {
    if (expandedCam === cameraId) {
      setExpandedCam(null)
      return
    }

    setExpandedCam(cameraId)
    try {
      const res = await fetch(`/api/cameras/${cameraId}/events`)
      if (res.ok) {
        const events = await res.json()
        setCameraEvents(prev => ({ ...prev, [cameraId]: events }))
      }
    } catch (err) {
      console.error('Failed to load camera sightings:', err)
    }
  }

  return (
    <div className="videowall-container">
      <div className="videowall-header">
        <div className="header-left">
          <h2><Video size={22} className="text-blue" /> Live Surveillance Feeds</h2>
          <span className="subtitle">Real-time CCTV optical streams with live vehicle plate extraction</span>
        </div>

        {/* Zone Selector */}
        <div className="zone-filters">
          <span>Filter Zone:</span>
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
      </div>

      <div className="video-grid">
        {filteredCameras.map(cam => {
          const events = cameraEvents[cam.camera_id] || []
          const isExpanded = expandedCam === cam.camera_id

          return (
            <div key={cam.id || cam.camera_id} className="camera-card">
              <div className="camera-card-header">
                <div className="cam-title">
                  <Radio size={16} className="text-blue animate-pulse" />
                  <strong>{cam.name}</strong>
                </div>
                <span className="badge-zone">{cam.zone_id}</span>
              </div>

              {/* Live Video Feed Image (MJPEG Stream) */}
              <div className="video-viewport">
                <img
                  src={`/api/cameras/${cam.camera_id}/live`}
                  alt={cam.name}
                  className="cctv-live-feed-img"
                  loading="lazy"
                />
                <div className="live-overlay">
                  <span className="live-dot"></span> LIVE • OPTICAL CCTV
                </div>
              </div>

              <div className="camera-card-footer">
                <div className="cam-meta">
                  <span className="meta-item">ID: <code>{cam.camera_id}</code></span>
                  <span className="meta-item text-green">● Active (TCP)</span>
                </div>

                <button
                  className={`btn-cam-events ${isExpanded ? 'active' : ''}`}
                  onClick={() => toggleCameraEvents(cam.camera_id)}
                  title="Check vehicles passing this camera"
                >
                  <Car size={13} /> Check Vehicles {isExpanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                </button>
              </div>

              {/* Expandable Vehicles Passed List */}
              {isExpanded && (
                <div className="cam-events-drawer">
                  <div className="drawer-header">
                    <span>Recent Vehicles Passed ({events.length})</span>
                  </div>

                  {events.length === 0 ? (
                    <div className="drawer-empty">
                      <span>No vehicles recorded on this camera yet.</span>
                      <small>Vehicles detected on stream will appear here in real-time.</small>
                    </div>
                  ) : (
                    <div className="drawer-list">
                      {events.map((evt, idx) => (
                        <div key={evt.event_id || idx} className="drawer-item">
                          <div className="drawer-item-left">
                            <span className="plate-pill">{evt.plate_number}</span>
                            <span className="type-badge">{evt.vehicle_type || 'car'}</span>
                            <span className="conf-badge">{Math.round((evt.confidence || 0.95) * 100)}%</span>
                          </div>

                          <div className="drawer-item-right">
                            <span className="time-text">
                              {evt.detected_at ? new Date(evt.detected_at).toLocaleTimeString() : 'Recent'}
                            </span>
                            {onSelectVehicle && (
                              <button
                                className="btn-mini-track"
                                onClick={() => onSelectVehicle({ plate: evt.plate_number })}
                                title="Plot route for this vehicle"
                              >
                                <Navigation size={12} />
                              </button>
                            )}
                          </div>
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
