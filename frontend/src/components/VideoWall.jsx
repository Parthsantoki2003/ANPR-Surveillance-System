import React, { useState, useEffect } from 'react'
import { Video, Radio, Car, ChevronDown, ChevronUp, Navigation, Search, ShieldAlert, Gauge, RefreshCw, Settings, Camera, Globe, Key, Check, X, Play, Square, Eye, EyeOff } from 'lucide-react'

// Visual verification map correlating official government names with on-camera visual OSD text
const VISUAL_CAMERA_MAP = {
  cam01: { osd: 'Chiman bhai Bridge CSITMS-32_PTZ2', city: 'Ahmedabad', desc: 'Overpass highway & bus corridor' },
  cam02: { osd: 'Janpath T CSITMS-10_PTZ2', city: 'Ahmedabad', desc: 'Traffic light junction & crosswalk' },
  cam03: { osd: 'O.N.G.C. Office Junction', city: 'Chandkheda / Ahmedabad', desc: 'Commercial corridor' },
  cam04: { osd: 'Paldi Circle Junction', city: 'Ahmedabad', desc: 'GSECTC bus transit & commercial circle' },
  cam05: { osd: 'Visat teen Rasta Highway', city: 'Sabarmati / Gandhinagar', desc: 'Arterial 3-way highway' },
  cam06: { osd: 'Madhuram Bypass Road Fix-2 (From Aksharvadi)', city: 'Junagadh', desc: 'Bypass road with traffic & pedestrians' },
  cam07: { osd: 'Hero Showroom Highway Point', city: 'Gir Somnath / Veraval', desc: 'Interstate highway' },
  cam08: { osd: 'Majewadi Gate Outer Circle', city: 'Junagadh', desc: 'Ring road junction' },
  cam09: { osd: 'Junagadh New Bypass Circle', city: 'Junagadh', desc: 'Multi-lane bypass' },
  cam10: { osd: 'Char Chowk Commercial Hub', city: 'Junagadh', desc: 'Town center crossroads' },
  cam11: { osd: 'Dolatpara Industrial Corridor', city: 'Junagadh', desc: 'Freight route' },
  cam12: { osd: 'Tri Mandir Adalaj Tollnaka', city: 'Adalaj / Gandhinagar', desc: 'Toll plaza & expressway' },
  cam13: { osd: 'CN Vidhyalaya Campus', city: 'Ahmedabad', desc: 'School perimeter' },
  cam14: { osd: 'Delight Boulevard Arterial', city: 'Ahmedabad', desc: 'Urban arterial road' },
  cam15: { osd: 'Suvidha Park Crossroad', city: 'Ahmedabad', desc: 'Suburban intersection' },
  cam16: { osd: 'Visat Portal 2', city: 'Gandhinagar Hwy', desc: 'Highway transit' },
  cam17: { osd: 'Rajkot Bus Port Terminal Entry', city: 'Rajkot', desc: 'Inter-city bus terminal' },
  cam18: { osd: 'Rajkot Ring Road Junction', city: 'Rajkot', desc: 'Highway connector' },
  cam19: { osd: 'Khaparia Gram Panchayat Gandevi', city: 'Navsari', desc: 'Rural highway checkpost' },
  cam20: { osd: 'Mohanpura Central Gate', city: 'Ahmedabad', desc: 'Historic district' },
  cam21: { osd: 'Patan Dethali Char Rasta', city: 'Patan', desc: 'North Gujarat transit' },
  cam30: { osd: 'Gandhidham Rambaugh P2', city: 'Kutch', desc: 'Port highway' },
}

function VideoWall({ cameras = [], onSelectVehicle, onRefreshCameras }) {
  const [selectedZone, setSelectedZone] = useState('ALL')
  const [cameraEvents, setCameraEvents] = useState({})
  const [expandedCam, setExpandedCam] = useState(null)
  const [filterSearch, setFilterSearch] = useState('')
  const [isRefreshing, setIsRefreshing] = useState(false)

  // Live stream settings modal state
  const [showSettingsModal, setShowSettingsModal] = useState(false)
  const [activeTab, setActiveTab] = useState('sentinel')
  const [sentinelEmail, setSentinelEmail] = useState('parthsantoki5834@gmail.com')
  const [sentinelPassword, setSentinelPassword] = useState('9D4P-2WNN-ZFG2')
  const [customRtspUrl, setCustomRtspUrl] = useState('')
  const [saveStatus, setSaveStatus] = useState('')

  // On-demand streaming: only cameras explicitly opened will stream live video
  // Defaults to 'cam06' (Junagadh Madhuram Bypass with clear daylight car detection)
  const [activeStreams, setActiveStreams] = useState(new Set(['cam06']))
  const [multiStreamEnabled, setMultiStreamEnabled] = useState(false)

  const toggleStream = (cameraId, e) => {
    if (e) e.stopPropagation()
    setActiveStreams(prev => {
      if (multiStreamEnabled) {
        const next = new Set(prev)
        if (next.has(cameraId)) next.delete(cameraId)
        else next.add(cameraId)
        return next
      } else {
        // Single focused stream mode: if clicked active, stop it; otherwise open ONLY this one
        if (prev.has(cameraId)) return new Set()
        return new Set([cameraId])
      }
    })
  }

  const stopAllStreams = () => {
    setActiveStreams(new Set())
  }
  // Auto-request cameras on mount if not yet received
  useEffect(() => {
    if (cameras.length === 0 && onRefreshCameras) {
      onRefreshCameras()
    }
  }, [cameras.length])

  // Load existing stream settings on mount
  useEffect(() => {
    fetch('/api/settings/live-source')
      .then(res => res.json())
      .then(data => {
        if (data.sentinel_email) setSentinelEmail(data.sentinel_email)
        if (data.custom_rtsp_url) setCustomRtspUrl(data.custom_rtsp_url)
      })
      .catch(err => console.error(err))
  }, [])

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

  const handleSaveSettings = async (mode) => {
    setSaveStatus('Connecting...')
    const controller = new AbortController()
    const timeoutId = setTimeout(() => controller.abort(), 6000)

    try {
      const payload = {
        mode,
        sentinel_email: sentinelEmail,
        sentinel_password: sentinelPassword,
        custom_rtsp_url: customRtspUrl,
      }
      const res = await fetch('/api/settings/live-source', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      })
      clearTimeout(timeoutId)

      if (res.ok) {
        setSaveStatus('✅ Connected successfully!')
        setTimeout(() => {
          setSaveStatus('')
          setShowSettingsModal(false)
          handleManualRefresh()
        }, 1200)
      } else {
        setSaveStatus('⚠️ Backend returned error (' + res.status + ')')
      }
    } catch (e) {
      clearTimeout(timeoutId)
      if (e.name === 'AbortError') {
        setSaveStatus('⚠️ Connection timed out. Ensure backend is running on port 8000.')
      } else {
        setSaveStatus('⚠️ Cannot reach backend. Is server running on port 8000?')
      }
    }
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
          <span className="subtitle">Real-time CCTV optical streams with deep learning YOLOv8 + EasyOCR plate extraction</span>
        </div>

        {/* Live Source Switcher & Zone Filters */}
        <div className="videowall-actions">
          {/* Active Feeds Telemetry */}
          <div className="chip-streaming-status">
            <Radio size={12} className={activeStreams.size > 0 ? "text-green animate-pulse" : "text-muted"} />
            <span>Streaming: <strong>{activeStreams.size}</strong> active</span>
          </div>

          <button
            className={`btn-stream-mode-toggle ${multiStreamEnabled ? 'active' : ''}`}
            onClick={() => setMultiStreamEnabled(!multiStreamEnabled)}
            title={multiStreamEnabled ? "Currently multi-stream. Click to switch to Single Focus mode." : "Currently single focus mode (only clicked camera streams). Click to allow multi-camera streaming."}
          >
            {multiStreamEnabled ? <Eye size={13} /> : <EyeOff size={13} />}
            <span>{multiStreamEnabled ? 'Multi-Stream' : 'Single Focus'}</span>
          </button>

          {activeStreams.size > 0 && (
            <button
              className="btn-stop-all-feeds"
              onClick={stopAllStreams}
              title="Stop all active video streams to conserve bandwidth"
            >
              <Square size={11} fill="currentColor" />
              <span>Stop All</span>
            </button>
          )}

          <button
            className="btn-live-source-settings"
            onClick={() => setShowSettingsModal(true)}
            title="Configure Sentinel Grid credentials or custom live camera"
          >
            <Settings size={14} />
            <span>Live Feed Source</span>
          </button>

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

      {/* Live Feed Source & Credentials Settings Modal */}
      {showSettingsModal && (
        <div className="modal-overlay" onClick={() => setShowSettingsModal(false)}>
          <div className="modal-card" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title-group">
                <Camera size={18} className="text-blue" />
                <h3>Live Camera Feed Configuration</h3>
              </div>
              <button className="btn-close-modal" onClick={() => setShowSettingsModal(false)}>
                <X size={18} />
              </button>
            </div>

            <div className="modal-tabs">
              <button
                className={`modal-tab ${activeTab === 'sentinel' ? 'active' : ''}`}
                onClick={() => setActiveTab('sentinel')}
              >
                <Globe size={14} /> Sentinel Grid (Surat)
              </button>
              <button
                className={`modal-tab ${activeTab === 'webcam' ? 'active' : ''}`}
                onClick={() => setActiveTab('webcam')}
              >
                <Camera size={14} /> Physical Live Webcam
              </button>
              <button
                className={`modal-tab ${activeTab === 'custom' ? 'active' : ''}`}
                onClick={() => setActiveTab('custom')}
              >
                <Radio size={14} /> Custom RTSP Stream
              </button>
            </div>

            <div className="modal-body">
              {activeTab === 'sentinel' && (
                <div className="tab-pane">
                  <p className="tab-desc">
                    Connect directly to the physical <strong>Sentinel Live Camera Grid</strong> in Surat over authenticated RTSP (TCP port 8554).
                  </p>

                  <div className="form-group">
                    <label>Registered Hackathon Email</label>
                    <input
                      type="email"
                      placeholder="e.g. operator@sentinel.corp"
                      value={sentinelEmail}
                      onChange={e => setSentinelEmail(e.target.value)}
                      className="form-input"
                    />
                  </div>

                  <div className="form-group">
                    <label>Access Password (XXXX-XXXX-XXXX)</label>
                    <input
                      type="password"
                      placeholder="Enter Sentinel access key"
                      value={sentinelPassword}
                      onChange={e => setSentinelPassword(e.target.value)}
                      className="form-input"
                    />
                    <small className="help-text">Obtained from Sentinel Grid portal (cctv.corp8.cloud).</small>
                  </div>

                  <button
                    className="btn-modal-action"
                    onClick={() => handleSaveSettings('sentinel')}
                  >
                    <Key size={14} /> Connect to Sentinel Live Grid
                  </button>
                </div>
              )}

              {activeTab === 'webcam' && (
                <div className="tab-pane">
                  <p className="tab-desc">
                    Stream directly from your <strong>Laptop / PC Live Camera</strong>. Point your camera at a car, toy car, or vehicle license plate on a phone screen, and watch real-time <strong>YOLOv8 + EasyOCR</strong> detect it live!
                  </p>

                  <div className="webcam-info-box">
                    <div className="info-icon">📹</div>
                    <div>
                      <strong>Camera 0: Physical Live Optical Sensor</strong>
                      <p>Active and streaming via OpenCV DirectShow.</p>
                    </div>
                  </div>

                  <button
                    className="btn-modal-action btn-webcam-action"
                    onClick={() => handleSaveSettings('webcam')}
                  >
                    <Camera size={14} /> Activate Live Webcam Mode
                  </button>
                </div>
              )}

              {activeTab === 'custom' && (
                <div className="tab-pane">
                  <p className="tab-desc">
                    Stream ANY live camera or IP camera using RTSP over TCP.
                  </p>

                  <div className="form-group">
                    <label>Live RTSP / HTTP Stream URL</label>
                    <input
                      type="text"
                      placeholder="rtsp://user:pass@192.168.1.50:554/live/ch0"
                      value={customRtspUrl}
                      onChange={e => setCustomRtspUrl(e.target.value)}
                      className="form-input"
                    />
                  </div>

                  <button
                    className="btn-modal-action"
                    onClick={() => handleSaveSettings('custom')}
                  >
                    <Check size={14} /> Connect Custom Stream
                  </button>
                </div>
              )}

              {saveStatus && (
                <div className="save-status-msg">
                  <span>{saveStatus}</span>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {filteredCameras.length === 0 ? (
        <div className="empty-videowall-card">
          <div className="empty-icon-radar">🛰️</div>
          <h3>{cameras.length === 0 ? 'Connecting to Sentinel Camera Grid...' : `No cameras in zone "${selectedZone}"`}</h3>
          <p>
            {cameras.length === 0
              ? 'Synchronizing 31 optical surveillance camera streams from Sentinel Grid (103.250.160.189:8554)...'
              : 'Select "ALL" from the Zone filter in the top right to view all active cameras across Gujarat.'}
          </p>
          {cameras.length === 0 ? (
            <button
              className="btn-retry-cameras"
              onClick={() => {
                if (onRefreshCameras) onRefreshCameras()
                handleManualRefresh()
              }}
            >
              <RefreshCw size={15} className={isRefreshing ? 'animate-spin' : ''} /> Reload Camera Grid
            </button>
          ) : (
            <button className="btn-retry-cameras" onClick={() => setSelectedZone('ALL')}>
              Reset Zone to ALL
            </button>
          )}
        </div>
      ) : (
        <div className="video-grid">
        {filteredCameras.map(cam => {
          const events = cameraEvents[cam.camera_id] || []
          const isExpanded = expandedCam === cam.camera_id
          const isPhysicalWebcam = cam.camera_id === 'cam-live'

          const filteredEvents = filterSearch.trim()
            ? events.filter(e =>
                e.plate_number?.toLowerCase().includes(filterSearch.toLowerCase()) ||
                e.vehicle_type?.toLowerCase().includes(filterSearch.toLowerCase()) ||
                e.vehicle_model?.toLowerCase().includes(filterSearch.toLowerCase())
              )
            : events

          const isStreaming = activeStreams.has(cam.camera_id)

          return (
            <div
              key={cam.id || cam.camera_id}
              className={`camera-card ${isExpanded ? 'is-card-expanded' : ''} ${isPhysicalWebcam ? 'webcam-card' : ''} ${isStreaming ? 'streaming-live' : 'streaming-standby'}`}
            >
              <div className="camera-card-header">
                <div className="cam-title">
                  <Radio size={16} className={isPhysicalWebcam ? 'text-red animate-pulse' : (isStreaming ? 'text-green animate-pulse' : 'text-blue')} />
                  <div>
                    <strong>{cam.name}</strong>
                    {VISUAL_CAMERA_MAP[cam.camera_id] && (
                      <div className="cam-visual-note" title="Visual verification from live camera OSD">
                        <span className="visual-tag">OSD:</span> {VISUAL_CAMERA_MAP[cam.camera_id].osd}
                      </div>
                    )}
                  </div>
                </div>
                <div className="card-header-tags">
                  <span className={`badge-zone ${isPhysicalWebcam ? 'badge-webcam' : ''}`}>
                    {isPhysicalWebcam ? '🔴 LOCAL OPTICAL' : cam.zone_id}
                  </span>
                  {isStreaming && <span className="badge-live-tag">🔴 ON AIR</span>}
                </div>
              </div>

              {/* Real Video Viewport: Only stream live video if camera is opened */}
              {isStreaming ? (
                <div className="video-viewport viewport-active">
                  <img
                    src={`/api/cameras/${cam.camera_id}/live`}
                    alt={cam.name}
                    className="cctv-live-feed-img"
                  />
                  <div className="live-overlay">
                    <span className={`live-dot ${isPhysicalWebcam ? 'dot-red' : ''}`}></span>
                    {isPhysicalWebcam ? 'LIVE • PHYSICAL WEBCAM' : 'LIVE • REAL CCTV FEED'}
                  </div>
                  <div className="hud-corner top-right">
                    <span>YOLOv8 • EasyOCR</span>
                  </div>
                  <button
                    className="btn-feed-ctrl btn-feed-stop"
                    onClick={(e) => toggleStream(cam.camera_id, e)}
                    title="Stop streaming this camera"
                  >
                    <Square size={11} fill="currentColor" /> Stop Feed
                  </button>
                </div>
              ) : (
                <div
                  className="video-viewport viewport-standby"
                  onClick={(e) => toggleStream(cam.camera_id, e)}
                  title={`Click to open live feed for ${cam.name}`}
                >
                  <div className="standby-overlay-grid"></div>
                  <div className="standby-content">
                    <div className="standby-icon-wrap">
                      <Camera size={26} className="standby-cam-icon" />
                    </div>
                    <span className="standby-label">STANDBY // READY</span>
                    <button
                      className="btn-feed-ctrl btn-feed-start"
                      onClick={(e) => toggleStream(cam.camera_id, e)}
                    >
                      <Play size={12} fill="currentColor" /> Open Live Feed
                    </button>
                    <span className="standby-meta">Click to stream live</span>
                  </div>
                  <div className="hud-corner top-left">
                    <span>STANDBY</span>
                  </div>
                  <div className="hud-corner top-right">
                    <span>YOLOv8 Ready</span>
                  </div>
                </div>
              )}

              {/* Recently Passed License Plates Live Bar */}
              <div className="camera-live-plates-strip">
                <div className="strip-title">
                  <span className="live-dot-mini"></span>
                  <span>DETECTED PLATES:</span>
                </div>
                <div className="strip-plates">
                  {events.length === 0 ? (
                    <span className="strip-empty">Running neural detection...</span>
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
                  <span className="meta-item text-green">● Active (YOLOv8)</span>
                </div>

                <button
                  className={`btn-cam-events ${isExpanded ? 'active' : ''}`}
                  onClick={() => toggleCameraEvents(cam.camera_id)}
                  title="Check all vehicles passing this camera"
                >
                  <Car size={13} />
                  <span>Detected Vehicles ({events.length})</span>
                  {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </button>
              </div>

              {/* Expandable Passed Vehicles Inspector Drawer */}
              {isExpanded && (
                <div className="cam-events-drawer">
                  <div className="drawer-header">
                    <div className="drawer-title-group">
                      <Car size={15} className="text-blue" />
                      <strong>Vehicles Detected at Camera {cam.camera_id.toUpperCase()}</strong>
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
                      <span>No matching vehicles detected.</span>
                      <small>Vehicles recognized by YOLOv8 will appear here in real-time.</small>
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
                                {Math.round((evt.confidence || 0.98) * 100)}% Conf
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
      )}
    </div>
  )
}

export default VideoWall
