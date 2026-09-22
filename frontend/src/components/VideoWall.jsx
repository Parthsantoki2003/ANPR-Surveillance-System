import React, { useState, useEffect, useRef } from 'react'
import Hls from 'hls.js'
import {
  Video, Radio, Car, ChevronDown, ChevronUp,
  Navigation, Search, ShieldAlert, Gauge,
  RefreshCw, Settings, Camera, Globe, Key,
  Check, X, Play, Square, Eye, EyeOff, Download,
  Cpu, Sparkles
} from 'lucide-react'

const CAMERA_CITY = {
  cam01: 'Ahmedabad', cam02: 'Ahmedabad', cam03: 'Ahmedabad',
  cam04: 'Ahmedabad', cam05: 'Gandhinagar', cam06: 'Junagadh',
  cam07: 'Veraval', cam08: 'Junagadh', cam09: 'Junagadh',
  cam10: 'Junagadh', cam11: 'Junagadh', cam12: 'Adalaj',
  cam13: 'Ahmedabad', cam14: 'Ahmedabad', cam15: 'Ahmedabad',
  cam16: 'Gandhinagar', cam17: 'Rajkot', cam18: 'Rajkot',
  cam19: 'Navsari', cam20: 'Ahmedabad', cam21: 'Patan',
  cam30: 'Kutch',
}

function HlsPlayer({ src, className, fallbackSrc }) {
  const videoRef = useRef(null)
  const [useFallback, setUseFallback] = useState(false)

  useEffect(() => {
    const video = videoRef.current
    if (!video || useFallback) return

    let hls = null
    if (Hls.isSupported()) {
      hls = new Hls({
        enableWorker: true,
        lowLatencyMode: true,
        backBufferLength: 60,
        maxBufferLength: 30,
      })
      hls.loadSource(src)
      hls.attachMedia(video)
      hls.on(Hls.Events.MANIFEST_PARSED, () => {
        video.play().catch(() => {})
      })
      hls.on(Hls.Events.ERROR, (evt, data) => {
        if (data.fatal) {
          setUseFallback(true)
        }
      })
    } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
      video.src = src
      video.play().catch(() => {})
    } else {
      setUseFallback(true)
    }

    return () => {
      if (hls) hls.destroy()
    }
  }, [src, useFallback])

  if (useFallback) {
    return (
      <img
        src={fallbackSrc}
        alt="Live CCTV feed"
        className={className}
        onError={(e) => {
          setTimeout(() => {
            if (e.target) e.target.src = `${fallbackSrc}?retry=${Date.now()}`
          }, 2500)
        }}
      />
    )
  }

  return (
    <video
      ref={videoRef}
      className={className}
      muted
      playsInline
      autoPlay
      controls={false}
      style={{ objectFit: 'cover', width: '100%', height: '100%' }}
    />
  )
}

function VideoWall({ cameras = [], onSelectVehicle, onRefreshCameras }) {
  const [selectedZone, setSelectedZone] = useState('ALL')
  const [cameraEvents, setCameraEvents] = useState({})
  const [expandedCam, setExpandedCam] = useState(null)
  const [filterSearch, setFilterSearch] = useState('')
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [showSettingsModal, setShowSettingsModal] = useState(false)
  const [activeTab, setActiveTab] = useState('sentinel')
  const [sentinelEmail, setSentinelEmail] = useState('parthsantoki5834@gmail.com')
  const [sentinelPassword, setSentinelPassword] = useState('9D4P-2WNN-ZFG2')
  const [customRtspUrl, setCustomRtspUrl] = useState('')
  const [saveStatus, setSaveStatus] = useState('')
  const [activeStreams, setActiveStreams] = useState(new Set())
  const [multiStreamEnabled, setMultiStreamEnabled] = useState(true)
  const [feedMode, setFeedMode] = useState('ai') // Default to 'ai' (Neural ANPR Overlay with 0ms load)

  useEffect(() => {
    if (cameras.length > 0 && activeStreams.size === 0) {
      // Auto-stream the top 6 cameras for smooth 60fps video wall performance
      setActiveStreams(new Set(cameras.slice(0, 6).map(c => c.camera_id)))
    }
  }, [cameras])

  // When zone selection changes, automatically stream all cameras in that zone
  const handleZoneSelect = (zone) => {
    setSelectedZone(zone)
    const targetCams = zone === 'ALL' ? cameras.slice(0, 6) : cameras.filter(c => c.zone_id === zone)
    setActiveStreams(new Set(targetCams.map(c => c.camera_id)))
  }

  const toggleStream = (cameraId, e) => {
    if (e) e.stopPropagation()
    setActiveStreams(prev => {
      if (multiStreamEnabled) {
        const next = new Set(prev)
        if (next.has(cameraId)) next.delete(cameraId)
        else next.add(cameraId)
        return next
      }
      if (prev.has(cameraId)) return new Set()
      return new Set([cameraId])
    })
  }

  const streamGrid6 = () => {
    setActiveStreams(new Set(filteredCameras.slice(0, 6).map(c => c.camera_id)))
  }

  const streamAllStreams = () => {
    setActiveStreams(new Set(filteredCameras.map(c => c.camera_id)))
  }

  const stopAllStreams = () => setActiveStreams(new Set())

  const handleSnapshot = (camId, e) => {
    if (e) e.stopPropagation()
    const a = document.createElement('a')
    a.href = `/api/cameras/${camId}/live?t=${Date.now()}`
    a.download = `sentinel-${camId}-${Date.now()}.jpg`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
  }

  useEffect(() => {
    if (cameras.length === 0 && onRefreshCameras) onRefreshCameras()
  }, [cameras.length])

  useEffect(() => {
    fetch('/api/settings/live-source')
      .then(r => r.json())
      .then(d => {
        if (d.sentinel_email) setSentinelEmail(d.sentinel_email)
        if (d.custom_rtsp_url) setCustomRtspUrl(d.custom_rtsp_url)
      })
      .catch(() => {})
  }, [])

  const zones = ['ALL', ...new Set(cameras.map(c => c.zone_id).filter(Boolean))]
  const filteredCameras = selectedZone === 'ALL' ? cameras : cameras.filter(c => c.zone_id === selectedZone)

  const fetchCameraEvents = async () => {
    const updates = {}
    await Promise.all(
      filteredCameras.map(async (cam) => {
        try {
          const res = await fetch(`/api/cameras/${cam.camera_id}/events?limit=15`)
          if (res.ok) updates[cam.camera_id] = await res.json()
        } catch { /* ignore */ }
      })
    )
    setCameraEvents(prev => ({ ...prev, ...updates }))
  }

  useEffect(() => {
    fetchCameraEvents()
    const id = setInterval(fetchCameraEvents, 4000)
    return () => clearInterval(id)
  }, [selectedZone, cameras.length])

  const handleManualRefresh = async () => {
    setIsRefreshing(true)
    await fetchCameraEvents()
    setTimeout(() => setIsRefreshing(false), 400)
  }

  const handleSaveSettings = async (mode) => {
    setSaveStatus('Connecting...')
    try {
      const res = await fetch('/api/settings/live-source', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, sentinel_email: sentinelEmail, sentinel_password: sentinelPassword, custom_rtsp_url: customRtspUrl }),
      })
      if (res.ok) {
        setSaveStatus('Connected!')
        setTimeout(() => { setSaveStatus(''); setShowSettingsModal(false) }, 1200)
      } else {
        setSaveStatus('Error ' + res.status)
      }
    } catch {
      setSaveStatus('Cannot reach backend')
    }
  }

  const fmtTime = (iso) => {
    if (!iso) return ''
    try {
      const d = Math.max(0, Math.floor((new Date() - new Date(iso)) / 1000))
      if (d < 60) return `${d}s ago`
      return `${Math.floor(d / 60)}m ago`
    } catch { return '' }
  }

  return (
    <div className="videowall-container">
      {/* Header row */}
      <div className="videowall-header">
        <div className="vw-title">
          <Video size={16} className="text-cyan" />
          <span>Live Camera Feeds</span>
        </div>
        <div className="vw-controls">
          {activeStreams.size > 0 && (
            <span className="stream-badge">
              <Radio size={9} className="text-green dot-pulse" />
              {activeStreams.size} streaming
            </span>
          )}
          <div className="feed-mode-toggle" style={{ display: 'flex', gap: '4px' }}>
            <button
              className={`btn-icon-ghost ${feedMode === 'hls' ? 'active' : ''}`}
              onClick={() => setFeedMode('hls')}
              title="60 FPS Native HLS CDN Stream (Ultra-Smooth 1080p)"
            >
              <Sparkles size={13} /> HLS CDN (60 FPS)
            </button>
            <button
              className={`btn-icon-ghost ${feedMode === 'ai' ? 'active' : ''}`}
              onClick={() => setFeedMode('ai')}
              title="Real-Time Tactical Neural AI Overlay (YOLOv8 + EasyOCR)"
            >
              <Cpu size={13} /> Neural AI Overlay
            </button>
          </div>
          <button
            className={`btn-icon-ghost ${multiStreamEnabled ? 'active' : ''}`}
            onClick={() => setMultiStreamEnabled(!multiStreamEnabled)}
            title={multiStreamEnabled ? 'Multi-stream mode' : 'Single-focus mode'}
          >
            {multiStreamEnabled ? <Eye size={14} /> : <EyeOff size={14} />}
          </button>
          <button className="btn-icon-ghost" onClick={streamGrid6} title="Stream top 6 grid cameras for optimal performance">
            <Play size={13} fill="currentColor" /> Stream Grid (6)
          </button>
          <button className="btn-icon-ghost" onClick={streamAllStreams} title="Stream all cameras in active view">
            <Video size={13} /> Stream All
          </button>
          {activeStreams.size > 0 && (
            <button className="btn-icon-ghost" onClick={stopAllStreams} title="Stop all streams">
              <Square size={13} fill="currentColor" />
            </button>
          )}
          <button className="btn-icon-ghost" onClick={() => setShowSettingsModal(true)} title="Camera settings">
            <Settings size={14} />
          </button>
          <div className="zone-filter-row">
            {zones.map(z => (
              <button
                key={z}
                className={`btn-zone ${selectedZone === z ? 'active' : ''}`}
                onClick={() => handleZoneSelect(z)}
              >
                {z}
              </button>
            ))}
          </div>
          <button className={`btn-icon-ghost ${isRefreshing ? 'spin' : ''}`} onClick={handleManualRefresh}>
            <RefreshCw size={13} />
          </button>
        </div>
      </div>

      {/* Settings Modal */}
      {showSettingsModal && (
        <div className="modal-overlay" onClick={() => setShowSettingsModal(false)}>
          <div className="modal-card" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <span className="modal-title">Camera Feed Source</span>
              <button className="btn-icon-ghost" onClick={() => setShowSettingsModal(false)}>
                <X size={16} />
              </button>
            </div>
            <div className="modal-tabs">
              {['sentinel', 'webcam', 'custom'].map(t => (
                <button key={t} className={`modal-tab ${activeTab === t ? 'active' : ''}`} onClick={() => setActiveTab(t)}>
                  {t === 'sentinel' ? <><Globe size={12} /> Sentinel Grid</> :
                   t === 'webcam' ? <><Camera size={12} /> Webcam</> :
                   <><Radio size={12} /> Custom RTSP</>}
                </button>
              ))}
            </div>
            <div className="modal-body">
              {activeTab === 'sentinel' && (
                <div className="tab-pane">
                  <p className="tab-desc">Connect to the Sentinel Live Camera Grid via authenticated RTSP over TCP.</p>
                  <div className="form-group">
                    <label>Email</label>
                    <input type="email" value={sentinelEmail} onChange={e => setSentinelEmail(e.target.value)} className="form-input" />
                  </div>
                  <div className="form-group">
                    <label>Password</label>
                    <input type="password" value={sentinelPassword} onChange={e => setSentinelPassword(e.target.value)} className="form-input" />
                  </div>
                  <button className="btn-modal-action" onClick={() => handleSaveSettings('sentinel')}>
                    <Key size={13} /> Connect
                  </button>
                </div>
              )}
              {activeTab === 'webcam' && (
                <div className="tab-pane">
                  <p className="tab-desc">Stream from your local webcam. YOLOv8 + EasyOCR will detect license plates in real time.</p>
                  <button className="btn-modal-action" onClick={() => handleSaveSettings('webcam')}>
                    <Camera size={13} /> Activate Webcam
                  </button>
                </div>
              )}
              {activeTab === 'custom' && (
                <div className="tab-pane">
                  <p className="tab-desc">Connect any IP camera via RTSP or HTTP stream URL.</p>
                  <div className="form-group">
                    <label>Stream URL</label>
                    <input type="text" placeholder="rtsp://user:pass@192.168.1.1:554/live" value={customRtspUrl} onChange={e => setCustomRtspUrl(e.target.value)} className="form-input" />
                  </div>
                  <button className="btn-modal-action" onClick={() => handleSaveSettings('custom')}>
                    <Check size={13} /> Connect
                  </button>
                </div>
              )}
              {saveStatus && <div className="save-status-msg">{saveStatus}</div>}
            </div>
          </div>
        </div>
      )}

      {/* Camera Grid */}
      {filteredCameras.length === 0 ? (
        <div className="empty-state">
          <Camera size={32} className="text-muted" />
          <p>{cameras.length === 0 ? 'Connecting to Sentinel Camera Grid…' : `No cameras in zone "${selectedZone}"`}</p>
          {cameras.length === 0 && (
            <button className="btn-retry" onClick={() => { if (onRefreshCameras) onRefreshCameras() }}>
              <RefreshCw size={13} /> Retry
            </button>
          )}
        </div>
      ) : (
        <div className="video-grid">
          {filteredCameras.map(cam => {
            const events = cameraEvents[cam.camera_id] || []
            const isExpanded = expandedCam === cam.camera_id
            const isWebcam = cam.camera_id === 'cam-live'
            const isStreaming = activeStreams.has(cam.camera_id)
            const city = CAMERA_CITY[cam.camera_id] || cam.zone_id || ''
            const filteredEvents = filterSearch.trim()
              ? events.filter(e =>
                  e.plate_number?.toLowerCase().includes(filterSearch.toLowerCase()) ||
                  e.vehicle_type?.toLowerCase().includes(filterSearch.toLowerCase())
                )
              : events

            return (
              <div
                key={cam.id || cam.camera_id}
                className={`camera-card ${isStreaming ? 'streaming-live' : ''} ${isExpanded ? 'card-expanded' : ''}`}
              >
                {/* Card Header */}
                <div className="cam-card-header">
                  <div className="cam-name-row">
                    <Radio size={10} className={isWebcam ? 'text-red dot-pulse' : isStreaming ? 'text-green dot-pulse' : 'text-muted'} />
                    <span className="cam-name">{cam.name}</span>
                    {city && <span className="cam-city">{city}</span>}
                  </div>
                  <div className="cam-header-right">
                    <span className="cam-id-badge">{cam.camera_id}</span>
                    {isStreaming && <span className="on-air-badge">ON AIR</span>}
                  </div>
                </div>

                {/* Video Viewport */}
                {isStreaming ? (
                  <div className="video-viewport viewport-active">
                    {feedMode === 'hls' && !isWebcam ? (
                      <HlsPlayer
                        src={`https://cctv.corp8.cloud/${cam.camera_id}/index.m3u8`}
                        className="cctv-feed-img"
                        fallbackSrc={`/api/cameras/${cam.camera_id}/live`}
                      />
                    ) : (
                      <img
                        src={`/api/cameras/${cam.camera_id}/live`}
                        alt={cam.name}
                        className="cctv-feed-img"
                        onError={(e) => {
                          setTimeout(() => {
                            if (e.target) {
                              e.target.src = `/api/cameras/${cam.camera_id}/live?retry=${Date.now()}`
                            }
                          }, 2500)
                        }}
                      />
                    )}
                    <div className="feed-status-bar">
                      <span className="live-indicator">
                        <span className="dot-live" />
                        {isWebcam ? 'WEBCAM' : feedMode === 'hls' ? 'HLS CDN • 60 FPS' : 'NEURAL AI OVERLAY'}
                      </span>
                      <div className="feed-actions">
                        <button className="btn-feed-action" onClick={(e) => handleSnapshot(cam.camera_id, e)} title="Snapshot">
                          <Download size={11} />
                        </button>
                        <button className="btn-feed-action btn-stop" onClick={(e) => toggleStream(cam.camera_id, e)} title="Stop">
                          <Square size={10} fill="currentColor" />
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="video-viewport viewport-standby" onClick={(e) => toggleStream(cam.camera_id, e)}>
                    <Camera size={22} className="standby-cam-icon" />
                    <span className="standby-label">Click to stream</span>
                  </div>
                )}

                {/* Detected Plates Strip */}
                <div className="plates-strip">
                  {events.length === 0 ? (
                    <span className="plates-empty">No detections yet</span>
                  ) : (
                    <div className="plates-row">
                      {events.slice(0, 4).map((evt, i) => (
                        <button
                          key={evt.event_id || i}
                          className={`plate-chip ${evt.is_threat ? 'plate-threat' : ''}`}
                          onClick={() => onSelectVehicle && onSelectVehicle({ plate: evt.plate_number })}
                          title={`Track ${evt.plate_number}`}
                        >
                          {evt.plate_number}
                          {evt.is_threat && <ShieldAlert size={9} />}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {/* Card Footer */}
                <div className="cam-card-footer">
                  <button
                    className={`btn-toggle-events ${isExpanded ? 'active' : ''}`}
                    onClick={() => { setExpandedCam(isExpanded ? null : cam.camera_id); setFilterSearch('') }}
                  >
                    <Car size={12} />
                    <span>{events.length} vehicles</span>
                    {isExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                  </button>
                </div>

                {/* Events Drawer */}
                {isExpanded && (
                  <div className="events-drawer">
                    <div className="drawer-search">
                      <Search size={12} className="text-muted" />
                      <input
                        type="text"
                        placeholder="Filter plate or type..."
                        value={filterSearch}
                        onChange={e => setFilterSearch(e.target.value)}
                        className="drawer-search-input"
                      />
                    </div>
                    {filteredEvents.length === 0 ? (
                      <div className="drawer-empty">No vehicles detected yet</div>
                    ) : (
                      <div className="drawer-list">
                        {filteredEvents.map((evt, i) => (
                          <div key={evt.event_id || i} className={`drawer-item ${evt.is_threat ? 'drawer-threat' : ''}`}>
                            <div className={`plate-card ${evt.is_threat ? 'plate-card-threat' : ''}`}>
                              <span className="plate-ind">IND</span>
                              <span className="plate-num">{evt.plate_number}</span>
                            </div>
                            <div className="vehicle-info">
                              <span className="vehicle-type">{evt.vehicle_type || 'Vehicle'}</span>
                              <div className="vehicle-meta">
                                {evt.is_threat && <span className="threat-label"><ShieldAlert size={10} /> Threat</span>}
                                <span><Gauge size={10} /> {evt.speed_kmh || '–'} km/h</span>
                                <span>{Math.round((evt.confidence || 0) * 100)}%</span>
                                <span>{fmtTime(evt.detected_at)}</span>
                              </div>
                            </div>
                            {onSelectVehicle && (
                              <button className="btn-track-min" onClick={() => onSelectVehicle({ plate: evt.plate_number })}>
                                <Navigation size={11} /> Track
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
