import React, { useState, useEffect, useRef } from 'react'
import {
  MapPin,
  Video,
  ShieldAlert,
  Search,
  ListFilter,
  Radio,
  FileSpreadsheet,
  Eye,
  Cpu,
  Sun,
  Moon,
} from 'lucide-react'

import GISMap from './components/GISMap'
import VideoWall from './components/VideoWall'
import AlertPanel from './components/AlertPanel'
import VehicleSearch from './components/VehicleSearch'
import WatchlistManager from './components/WatchlistManager'
import { DEFAULT_CAMERAS } from './constants/cameras'
import './App.css'

function App() {
  const [cameras, setCameras] = useState(DEFAULT_CAMERAS)
  const [alerts, setAlerts] = useState([])
  const [events, setEvents] = useState([])
  const [watchlist, setWatchlist] = useState([])
  const [activeTab, setActiveTab] = useState('video')
  const [selectedVehicle, setSelectedVehicle] = useState(null)
  const [sseConnected, setSseConnected] = useState(false)
  const [clock, setClock] = useState('')
  const [itimsLightMode, setItimsLightMode] = useState(() => {
    try {
      return localStorage.getItem('sentinel_itims_theme') === 'light'
    } catch {
      return false
    }
  })
  const eventSourceRef = useRef(null)

  const toggleItimsTheme = () => {
    setItimsLightMode((prev) => {
      const next = !prev
      try {
        localStorage.setItem('sentinel_itims_theme', next ? 'light' : 'dark')
      } catch {
        // ignore
      }
      return next
    })
  }

  // Live UTC Clock
  useEffect(() => {
    const tick = () => setClock(new Date().toUTCString().slice(17, 25) + ' UTC')
    tick()
    const id = setInterval(tick, 1000)
    return () => clearInterval(id)
  }, [])

  // 1. Fetch Official Sentinel Cameras
  const fetchCameras = async () => {
    try {
      const res = await fetch('/api/cameras')
      if (res.ok) {
        const data = await res.json()
        if (Array.isArray(data) && data.length > 0) {
          setCameras(data)
        }
      }
    } catch (err) {
      console.error('Failed to load cameras:', err)
    }
  }

  // 2. Fetch Active Hot Watchlist
  const fetchWatchlist = async () => {
    try {
      const res = await fetch('/api/watchlist')
      if (res.ok) {
        setWatchlist(await res.json())
      }
    } catch (err) {
      // ignore
    }
  }

  // 3. Fetch Real Verified Plate Detections
  const fetchEvents = async () => {
    try {
      const res = await fetch('/api/events?limit=50')
      if (res.ok) {
        setEvents(await res.json())
      }
    } catch (err) {
      // ignore
    }
  }

  const [liveToastAlert, setLiveToastAlert] = useState(null)
  const seenAlertIdsRef = useRef(new Set())
  const initializedAlertsRef = useRef(false)

  // 4. Fetch Real Alert History & detect new watchlist hits
  const fetchAlertHistory = async () => {
    try {
      const res = await fetch('/api/alerts/history?limit=100')
      if (res.ok) {
        const data = await res.json()
        if (Array.isArray(data)) {
          if (!initializedAlertsRef.current) {
            data.forEach(a => { if (a.id) seenAlertIdsRef.current.add(String(a.id)) })
            initializedAlertsRef.current = true
          } else {
            for (const a of data) {
              const aid = String(a.id || `${a.plate_number}-${a.created_at}`)
              if (!seenAlertIdsRef.current.has(aid)) {
                seenAlertIdsRef.current.add(aid)
                setLiveToastAlert(a)
              }
            }
          }
          setAlerts(prev => {
            const byId = new Map()
            ;[...data, ...prev].forEach(item => {
              if (!item) return
              const k = String(item.id || `${item.plate_number}-${item.camera_id}-${item.created_at}`)
              if (!byId.has(k)) byId.set(k, item)
            })
            return Array.from(byId.values()).slice(0, 100)
          })
        }
      }
    } catch (err) {
      // ignore
    }
  }

  const handleSelectVehicle = (vehicle) => {
    setSelectedVehicle(vehicle)
    setActiveTab('map')
  }

  // Init + Auto Refresh Polling
  useEffect(() => {
    fetchCameras()
    fetchWatchlist()
    fetchEvents()
    fetchAlertHistory()

    const camTimer = setInterval(fetchCameras, 20000)
    const wlTimer = setInterval(fetchWatchlist, 6000)
    const evtTimer = setInterval(fetchEvents, 3000)
    const alertTimer = setInterval(fetchAlertHistory, 2500)

    return () => {
      clearInterval(camTimer)
      clearInterval(wlTimer)
      clearInterval(evtTimer)
      clearInterval(alertTimer)
    }
  }, [])

  // Live SSE Threat Stream
  useEffect(() => {
    const connectSSE = () => {
      try {
        const es = new EventSource('/api/alerts')
        eventSourceRef.current = es

        es.onopen = () => setSseConnected(true)
        es.onmessage = (event) => {
          try {
            const newAlert = JSON.parse(event.data)
            if (newAlert && newAlert.plate_number) {
              const aid = String(newAlert.id || `${newAlert.plate_number}-${newAlert.created_at}`)
              seenAlertIdsRef.current.add(aid)
              setLiveToastAlert(newAlert)
              setAlerts(prev => {
                const exists = prev.some(p => String(p.id) === String(newAlert.id))
                return exists ? prev : [newAlert, ...prev].slice(0, 100)
              })
            }
          } catch (e) {
            // Heartbeat
          }
        }
        es.onerror = () => {
          setSseConnected(false)
          es.close()
          setTimeout(connectSSE, 5000)
        }
      } catch (e) {
        setSseConnected(false)
      }
    }

    connectSSE()
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close()
      }
    }
  }, [])

  return (
    <div className={`sentinel-app-root ${itimsLightMode ? 'itims-light-mode' : ''}`}>
      {/* Unified Minimal Command Header */}
      <header className="tactical-header">
        <div className="header-left-group">
          <div className="header-brand">
            <div className="brand-logo-wrap">
              <Radio size={16} className="text-cyan" />
            </div>
            <div>
              <div className="brand-title-row">
                <span className="brand-title">SENTINEL</span>
                <span className="brand-badge-enterprise">SYSTEMS OPERATIONAL</span>
              </div>
              <div className="brand-subtitle">Statewide CCTV Telemetry &amp; ANPR Intelligence</div>
            </div>
          </div>

          {/* Primary Navigation Integrated in Command Bar */}
          <nav className="tab-navigation">
            <button
              className={`tab-btn ${activeTab === 'video' ? 'active' : ''}`}
              onClick={() => setActiveTab('video')}
            >
              <Video size={14} />
              <span>Video Wall</span>
              <span className="tab-badge">{cameras.length}</span>
            </button>

            <button
              className={`tab-btn ${activeTab === 'map' ? 'active' : ''}`}
              onClick={() => setActiveTab('map')}
            >
              <MapPin size={14} />
              <span>GIS Map</span>
              {selectedVehicle && <span className="tab-pill">{selectedVehicle.plate}</span>}
            </button>

            <button
              className={`tab-btn ${activeTab === 'alerts' ? 'active' : ''}`}
              onClick={() => setActiveTab('alerts')}
            >
              <ShieldAlert size={14} />
              <span>Threat Alerts</span>
              {alerts.length > 0 && <span className="tab-badge badge-threat">{alerts.length}</span>}
            </button>

            <button
              className={`tab-btn ${activeTab === 'search' ? 'active' : ''}`}
              onClick={() => setActiveTab('search')}
            >
              <Search size={14} />
              <span>Vehicle Search</span>
            </button>

            <button
              className={`tab-btn ${activeTab === 'watchlist' ? 'active' : ''}`}
              onClick={() => setActiveTab('watchlist')}
            >
              <ListFilter size={14} />
              <span>Watchlist</span>
              {watchlist.length > 0 && <span className="tab-count">{watchlist.length}</span>}
            </button>
          </nav>
        </div>

        {/* Right Compact Telemetry & Actions */}
        <div className="telemetry-bar">
          <div className="telemetry-stat-group">
            <div className="telemetry-stat">
              <span className="stat-label">NODES</span>
              <span className="stat-val">{cameras.length}</span>
            </div>
            <div className="telemetry-divider" />
            <div className="telemetry-stat">
              <span className="stat-label">OCR LOGS</span>
              <span className="stat-val text-cyan">{events.length}</span>
            </div>
            <div className="telemetry-divider" />
            <div className="telemetry-stat">
              <span className="stat-label">ALERTS</span>
              <span className={`stat-val ${alerts.length > 0 ? 'text-red' : ''}`}>{alerts.length}</span>
            </div>
          </div>

          <div className="telemetry-chip">
            <span className={`status-dot ${sseConnected ? 'dot-online' : 'dot-offline'}`} />
            <span>{sseConnected ? 'WHEP • GPU ACTIVE' : 'RECONNECTING'}</span>
          </div>

          <button
            type="button"
            onClick={toggleItimsTheme}
            className="btn-icon-ghost"
            title={itimsLightMode ? 'Switch to ITIMS Dark Aurora Theme' : 'Switch to ITIMS Light Executive Workspace'}
            style={{ width: 32, height: 32, borderRadius: 8, cursor: 'pointer' }}
          >
            {itimsLightMode ? <Moon size={14} /> : <Sun size={14} />}
          </button>

          <span className="header-clock">{clock}</span>

          <a href="/api/export" download className="btn-export-csv" title="Export Verified ANPR Sightings CSV">
            <FileSpreadsheet size={13} />
            <span>Export CSV</span>
          </a>
        </div>
      </header>

      {/* Live Watchlist Threat Intercept Toast Banner */}
      {liveToastAlert && (
        <div
          style={{
            background: 'linear-gradient(90deg, rgba(185, 28, 28, 0.96), rgba(127, 29, 29, 0.96))',
            borderBottom: '1px solid #f87171',
            padding: '7px 16px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            color: '#fff',
            fontSize: '12.5px',
            zIndex: 999,
            boxShadow: '0 4px 16px rgba(239, 68, 68, 0.35)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <ShieldAlert size={16} />
            <strong>WATCHLIST THREAT DETECTED:</strong>
            <span
              style={{
                background: '#090d16',
                color: '#fca5a5',
                border: '1px solid #ef4444',
                padding: '2px 8px',
                borderRadius: '4px',
                fontFamily: '"JetBrains Mono", monospace',
                fontWeight: 700,
              }}
            >
              {liveToastAlert.plate_number}
            </span>
            <span>
              at Camera <strong>{String(liveToastAlert.camera_id || '').toUpperCase()}</strong> ({liveToastAlert.severity || 'HIGH'})
            </span>
            <span style={{ opacity: 0.88 }}>{liveToastAlert.message}</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <button
              onClick={() => {
                setActiveTab('alerts')
                setLiveToastAlert(null)
              }}
              style={{
                background: '#fff',
                color: '#991b1b',
                border: 'none',
                borderRadius: '4px',
                padding: '4px 10px',
                fontSize: '11.5px',
                fontWeight: 700,
                cursor: 'pointer',
              }}
            >
              View in Threat Alerts
            </button>
            <button
              onClick={() => {
                handleSelectVehicle({ plate: liveToastAlert.plate_number })
                setLiveToastAlert(null)
              }}
              style={{
                background: 'rgba(0,0,0,0.35)',
                color: '#fff',
                border: '1px solid rgba(255,255,255,0.35)',
                borderRadius: '4px',
                padding: '4px 10px',
                fontSize: '11.5px',
                fontWeight: 600,
                cursor: 'pointer',
              }}
            >
              Trace GIS Route
            </button>
            <button
              onClick={() => setLiveToastAlert(null)}
              style={{
                background: 'transparent',
                color: '#fecaca',
                border: 'none',
                fontSize: '14px',
                cursor: 'pointer',
                padding: '2px 6px',
              }}
              title="Dismiss"
            >
              ✕
            </button>
          </div>
        </div>
      )}

      {/* Main Viewport */}
      <main className="main-viewport">
        {activeTab === 'map' && (
          <GISMap
            cameras={cameras}
            events={events}
            selectedVehicle={selectedVehicle}
            onSelectVehicle={handleSelectVehicle}
            onClearVehicle={() => setSelectedVehicle(null)}
            watchlist={watchlist}
          />
        )}

        {activeTab === 'video' && (
          <VideoWall
            cameras={cameras}
            watchlist={watchlist}
            onSelectVehicle={handleSelectVehicle}
            onRefreshCameras={fetchCameras}
            onAlertTriggered={fetchAlertHistory}
          />
        )}

        {activeTab === 'alerts' && (
          <AlertPanel
            alerts={alerts}
            onSelectVehicle={handleSelectVehicle}
          />
        )}

        {activeTab === 'search' && (
          <VehicleSearch
            onSearch={handleSelectVehicle}
          />
        )}

        {activeTab === 'watchlist' && (
          <WatchlistManager onWatchlistUpdated={() => { fetchWatchlist(); fetchAlertHistory() }} />
        )}
      </main>

      {/* Minimal Footer Status Bar */}
      <footer className="tactical-footer">
        <div className="footer-left">
          <span className="status-live-pulse"></span>
          <span>Gujarat Command &amp; Control Network</span>
          <span className="footer-divider">•</span>
          <span>Gateway <code>103.250.160.189:8889</code> (WebRTC WHEP)</span>
        </div>
        <div className="footer-right">
          <span>Engine: <strong>YOLOv8 CUDA (640p) + EasyOCR HSRP</strong></span>
          <span className="footer-divider">•</span>
          <span className="text-green">30 Nodes Online</span>
        </div>
      </footer>
    </div>
  )
}

export default App
