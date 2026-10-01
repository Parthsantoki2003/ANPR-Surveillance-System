import React, { useState, useEffect, useRef } from 'react'
import {
  MapPin,
  Video,
  ShieldAlert,
  AlertTriangle,
  X,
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
import CameraRegistry from './components/CameraRegistry'
import SystemHealth from './components/SystemHealth'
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

  useEffect(() => {
    if (liveToastAlert) {
      const timer = setTimeout(() => setLiveToastAlert(null), 8000);
      return () => clearTimeout(timer);
    }
  }, [liveToastAlert]);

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

  // Use non-blocking JSON polling (fetchAlertHistory every 2.5s above) instead of a persistent HTTP/1.1 EventSource
  // so multiple open browser tabs never exhaust Chrome's 6-connection-per-origin HTTP/1.1 limit.
  useEffect(() => {
    setSseConnected(true)
  }, [])

  return (
    <div className={`sentinel-app-root ${itimsLightMode ? 'itims-light-mode' : ''}`}>
      {/* Enterprise Sidebar */}
      <aside className="enterprise-sidebar">
        <div className="sidebar-brand">
          <div className="brand-logo-wrap">
            <Radio size={20} className="text-cyan" />
          </div>
          <div className="brand-text">
            <div className="brand-title">SENTINEL</div>
            <div className="brand-subtitle">Gov Dashboard</div>
          </div>
        </div>

        <nav className="sidebar-nav">
          <p className="sidebar-section-title">LIVE SURVEILLANCE</p>
          <button className={`sidebar-btn ${activeTab === 'video' ? 'active' : ''}`} onClick={() => setActiveTab('video')}>
            <Video size={18} /><span>Video Wall</span>
            <span className="sidebar-badge">{cameras.length}</span>
          </button>
          <button className={`sidebar-btn ${activeTab === 'map' ? 'active' : ''}`} onClick={() => setActiveTab('map')}>
            <MapPin size={18} /><span>GIS Tracking</span>
            {selectedVehicle && <span className="tab-pill" style={{marginLeft:'auto', fontSize:'10px'}}>{selectedVehicle.plate}</span>}
          </button>
          
          <p className="sidebar-section-title" style={{marginTop: '24px'}}>THREAT INTELLIGENCE</p>
          <button className={`sidebar-btn ${activeTab === 'alerts' ? 'active' : ''}`} onClick={() => setActiveTab('alerts')}>
            <ShieldAlert size={18} /><span>Active Threats</span>
            {alerts.length > 0 && <span className="sidebar-badge danger">{alerts.length}</span>}
          </button>
          <button className={`sidebar-btn ${activeTab === 'watchlist' ? 'active' : ''}`} onClick={() => setActiveTab('watchlist')}>
            <ListFilter size={18} /><span>Watchlist</span>
            {watchlist.length > 0 && <span className="sidebar-badge warning">{watchlist.length}</span>}
          </button>
          <button className={`sidebar-btn ${activeTab === 'search' ? 'active' : ''}`} onClick={() => setActiveTab('search')}>
            <Search size={18} /><span>Vehicle Search</span>
          </button>

          <p className="sidebar-section-title" style={{marginTop: '24px'}}>ADMINISTRATION (MODEL 1)</p>
          <button className={`sidebar-btn ${activeTab === 'registry' ? 'active' : ''}`} onClick={() => setActiveTab('registry')}>
            <FileSpreadsheet size={18} /><span>Camera Registry</span>
          </button>
          <button className={`sidebar-btn ${activeTab === 'health' ? 'active' : ''}`} onClick={() => setActiveTab('health')}>
            <Cpu size={18} /><span>System Health</span>
          </button>
        </nav>
        
        <div className="sidebar-footer">
          <div className="status-indicator">
            <span className="status-live-pulse"></span> SYSTEM ONLINE
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="enterprise-main">
        {/* Top Header */}
        <header className="enterprise-topbar">
           <div className="topbar-left">
             <h1 className="page-title">{activeTab === 'video' ? 'Live Video Wall' : activeTab === 'map' ? 'GIS Tracking' : activeTab === 'alerts' ? 'Active Threats' : activeTab === 'watchlist' ? 'Watchlist Manager' : activeTab === 'search' ? 'Vehicle Search' : activeTab === 'registry' ? 'Camera Registry' : 'System Health'}</h1>
           </div>
           
           <div className="topbar-right telemetry-bar">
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
               <span className="stat-label">HITS</span>
               <span className="stat-val text-red">{alerts.length}</span>
             </div>
             <div className="telemetry-divider" />
             <div className="telemetry-stat">
               <span className="stat-label">TIME</span>
               <span className="stat-val" style={{fontFamily: 'monospace'}}>{clock}</span>
             </div>
           </div>
        </header>
        
        {/* Live Toast Overlay */}
        {liveToastAlert && (
          <div style={{
            position: 'absolute',
            top: '80px',
            left: '50%',
            transform: 'translateX(-50%)',
            background: 'rgba(255, 69, 58, 0.15)',
            border: '1px solid rgba(255, 69, 58, 0.4)',
            backdropFilter: 'blur(16px)',
            color: '#ff453a',
            padding: '16px 32px',
            borderRadius: '12px',
            zIndex: 9999,
            display: 'flex',
            alignItems: 'center',
            gap: '16px',
            boxShadow: '0 8px 32px rgba(255, 69, 58, 0.25)',
            animation: 'slideDown 0.4s cubic-bezier(0.16, 1, 0.3, 1)',
            cursor: 'pointer'
          }} onClick={() => setLiveToastAlert(null)}>
            <AlertTriangle size={32} color="#ff453a" />
            <div>
              <h3 style={{ margin: 0, fontSize: '18px', fontWeight: '700', letterSpacing: '1px' }}>
                WATCHLIST THREAT INTERCEPTED
              </h3>
              <p style={{ margin: '4px 0 0 0', fontSize: '15px', color: '#fff' }}>
                <strong style={{ color: '#ff453a' }}>{liveToastAlert.plate_number}</strong> detected at <strong>{liveToastAlert.camera_id}</strong>
              </p>
              <p style={{ margin: '2px 0 0 0', fontSize: '12px', opacity: 0.8, color: '#fff' }}>
                {liveToastAlert.message || 'Immediate action required.'}
              </p>
            </div>
            <button style={{
              background: 'none', border: 'none', color: '#fff', opacity: 0.6, cursor: 'pointer', marginLeft: '16px'
            }} onClick={(e) => { e.stopPropagation(); setLiveToastAlert(null); }}>
              <X size={20} />
            </button>
          </div>
        )}
        {/* Main Viewport */}
      <main className="enterprise-viewport">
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

        {activeTab === 'registry' && (
          <CameraRegistry />
        )}

        {activeTab === 'health' && (
          <SystemHealth />
        )}
      </main>

            </div>
    </div>
  )
}

export default App