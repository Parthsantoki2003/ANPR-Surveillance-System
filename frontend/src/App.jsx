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
  const eventSourceRef = useRef(null)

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

  // 4. Fetch Real Alert History
  const fetchAlertHistory = async () => {
    try {
      const res = await fetch('/api/alerts/history')
      if (res.ok) {
        const data = await res.json()
        setAlerts(data)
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
    const wlTimer = setInterval(fetchWatchlist, 10000)
    const evtTimer = setInterval(fetchEvents, 5000)

    return () => {
      clearInterval(camTimer)
      clearInterval(wlTimer)
      clearInterval(evtTimer)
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
              setAlerts(prev => [newAlert, ...prev].slice(0, 100))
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
    <div className="sentinel-app-root">
      {/* Enterprise Header */}
      <header className="tactical-header">
        <div className="header-brand">
          <div className="brand-logo-wrap">
            <Radio size={20} className="text-cyan animate-pulse" />
          </div>
          <div>
            <div className="brand-title-row">
              <span className="brand-title">SENTINEL</span>
              <span className="brand-badge-enterprise">ANPR GRID v2.5</span>
            </div>
            <div className="brand-subtitle">Real-Time Vehicle Recognition &amp; Geospatial Tracking Grid</div>
          </div>
        </div>

        {/* Global Telemetry Bar */}
        <div className="telemetry-bar">
          <div className="telemetry-chip">
            <Radio size={13} className={sseConnected ? 'text-green animate-pulse' : 'text-red'} />
            <span>Grid Stream: <strong>{sseConnected ? 'LIVE • TCP' : 'CONNECTING'}</strong></span>
          </div>

          <div className="telemetry-chip">
            <Video size={13} className="text-cyan" />
            <span>Sensors: <strong>{cameras.length} Active</strong></span>
          </div>

          <div className="telemetry-chip">
            <ShieldAlert size={13} className={alerts.length > 0 ? 'text-red' : 'text-muted'} />
            <span>Threats: <strong>{alerts.length}</strong></span>
          </div>

          <span className="header-clock">{clock}</span>

          <a href="/api/export" download className="btn-export-csv" title="Export Verified ANPR Sightings CSV">
            <FileSpreadsheet size={13} /> Export CSV
          </a>
        </div>
      </header>

      {/* KPI Metric Overview Bar */}
      <section className="kpi-metric-bar">
        <div className="kpi-card">
          <div className="kpi-icon-wrap icon-cyan">
            <Video size={18} />
          </div>
          <div className="kpi-content">
            <span className="kpi-label">SURVEILLANCE CAMERAS</span>
            <div className="kpi-value-row">
              <span className="kpi-val">{cameras.length}</span>
              <span className="kpi-subval text-green">100% Operational</span>
            </div>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-icon-wrap icon-emerald">
            <Eye size={18} />
          </div>
          <div className="kpi-content">
            <span className="kpi-label">VERIFIED DETECTIONS</span>
            <div className="kpi-value-row">
              <span className="kpi-val">{events.length}</span>
              <span className="kpi-subval text-cyan">Real-Time Ingest</span>
            </div>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-icon-wrap icon-rose">
            <ShieldAlert size={18} />
          </div>
          <div className="kpi-content">
            <span className="kpi-label">WATCHLIST THREATS</span>
            <div className="kpi-value-row">
              <span className="kpi-val text-red">{alerts.length}</span>
              <span className="kpi-subval text-red">Active Intercepts</span>
            </div>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-icon-wrap icon-violet">
            <Cpu size={18} />
          </div>
          <div className="kpi-content">
            <span className="kpi-label">NEURAL INFERENCE</span>
            <div className="kpi-value-row">
              <span className="kpi-val">YOLOv8</span>
              <span className="kpi-subval text-cyan">EasyOCR • 720p HD</span>
            </div>
          </div>
        </div>
      </section>

      {/* Main Navigation Tabs */}
      <nav className="tab-navigation">
        <button
          className={`tab-btn ${activeTab === 'video' ? 'active' : ''}`}
          onClick={() => setActiveTab('video')}
        >
          <Video size={15} /> Live Video Wall
          <span className="tab-badge">{cameras.length}</span>
        </button>

        <button
          className={`tab-btn ${activeTab === 'map' ? 'active' : ''}`}
          onClick={() => setActiveTab('map')}
        >
          <MapPin size={15} /> GIS Map View
          {selectedVehicle && <span className="tab-pill">Tracking: {selectedVehicle.plate}</span>}
        </button>

        <button
          className={`tab-btn ${activeTab === 'alerts' ? 'active' : ''}`}
          onClick={() => setActiveTab('alerts')}
        >
          <ShieldAlert size={15} /> Threat Alerts
          {alerts.length > 0 && <span className="tab-badge badge-threat">{alerts.length}</span>}
        </button>

        <button
          className={`tab-btn ${activeTab === 'search' ? 'active' : ''}`}
          onClick={() => setActiveTab('search')}
        >
          <Search size={15} /> Vehicle Search
        </button>

        <button
          className={`tab-btn ${activeTab === 'watchlist' ? 'active' : ''}`}
          onClick={() => setActiveTab('watchlist')}
        >
          <ListFilter size={15} /> Watchlist Manager
          {watchlist.length > 0 && <span className="tab-count">{watchlist.length}</span>}
        </button>
      </nav>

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
            onSelectVehicle={handleSelectVehicle}
            onRefreshCameras={fetchCameras}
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
          <WatchlistManager />
        )}
      </main>

      {/* Footer Status Bar */}
      <footer className="tactical-footer">
        <div className="footer-left">
          <span className="status-live-pulse"></span>
          <span>Sentinel Camera Grid Integrator • Gujarat CCTV Network</span>
          <span className="footer-divider">|</span>
          <span>Public Gateway: <code>103.250.160.189:8554 (TCP)</code></span>
        </div>
        <div className="footer-right">
          <span>PTS Monotonic Synchronization Active</span>
          <span className="footer-divider">•</span>
          <span>Resolution: <strong>1280x720 HD</strong></span>
          <span className="footer-divider">•</span>
          <span className="text-green">All Grid Sensors Operational</span>
        </div>
      </footer>
    </div>
  )
}

export default App
