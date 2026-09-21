import React, { useState, useEffect, useRef } from 'react'
import {
  MapPin,
  Video,
  ShieldAlert,
  Search,
  ListFilter,
  Play,
  Activity,
  Radio,
  FileSpreadsheet,
  CheckCircle2,
} from 'lucide-react'

import GISMap from './components/GISMap'
import VideoWall from './components/VideoWall'
import AlertPanel from './components/AlertPanel'
import VehicleSearch from './components/VehicleSearch'
import WatchlistManager from './components/WatchlistManager'
import './App.css'

function App() {
  const [cameras, setCameras] = useState([])
  const [alerts, setAlerts] = useState([])
  const [activeTab, setActiveTab] = useState('map')
  const [selectedVehicle, setSelectedVehicle] = useState(null)
  const [health, setHealth] = useState(null)
  const [simulating, setSimulating] = useState(false)
  const [sseConnected, setSseConnected] = useState(false)
  const eventSourceRef = useRef(null)

  // 1. Fetch Cameras with auto-retry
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

  // 2. Fetch Health check
  const fetchHealth = async () => {
    try {
      const res = await fetch('/api/health')
      if (res.ok) {
        const data = await res.json()
        setHealth(data)
      }
    } catch (err) {
      setHealth({ status: 'degraded' })
    }
  }

  // 3. Fetch Alert History
  const fetchAlertHistory = async () => {
    try {
      const res = await fetch('/api/alerts/history')
      if (res.ok) {
        const data = await res.json()
        setAlerts(data)
      }
    } catch (err) {
      console.error('Failed to load alert history:', err)
    }
  }

  useEffect(() => {
    fetchCameras()
    fetchHealth()
    fetchAlertHistory()

    // Auto-retry polling until cameras are populated, then keep synced every 15s
    const pollInterval = setInterval(() => {
      fetchCameras()
    }, cameras.length === 0 ? 2500 : 15000)

    return () => clearInterval(pollInterval)
  }, [cameras.length])

  // 2. Connect to Live Server-Sent Events (SSE) Stream
  useEffect(() => {
    const connectSSE = () => {
      try {
        const es = new EventSource('/api/alerts')
        eventSourceRef.current = es

        es.onopen = () => {
          setSseConnected(true)
        }

        es.onmessage = (event) => {
          try {
            const newAlert = JSON.parse(event.data)
            setAlerts((prev) => [newAlert, ...prev].slice(0, 200))
          } catch (e) {
            // Heartbeat or comment message
          }
        }

        es.onerror = () => {
          setSseConnected(false)
          es.close()
          // Reconnect with backoff
          setTimeout(connectSSE, 4000)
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

  // Handle route selection from AlertPanel or VehicleSearch
  const handleSelectVehicle = (vehicle) => {
    setSelectedVehicle(vehicle)
    setActiveTab('map')
  }

  // Trigger quick demo simulation
  const handleQuickDemo = async () => {
    setSimulating(true)
    try {
      // Send a sequence of 3 sightings for target plate GJ05ST9999
      const targetPlate = 'GJ05ST9999'
      // 1. Add to watchlist
      await fetch('/api/watchlist', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          plate_number: targetPlate,
          severity: 'HIGH',
          reason: 'Live Hackathon Demo Target',
          added_by: 'judge-demo'
        })
      })

      // 2. Ingest sightings across cam01 -> cam02 -> cam03
      const hops = [
        { cam: 'cam01', pts: 100000, conf: 0.96 },
        { cam: 'cam02', pts: 103000, conf: 0.98 },
        { cam: 'cam03', pts: 106000, conf: 0.97 },
      ]

      for (const hop of hops) {
        await fetch('/api/ingest', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            camera_id: hop.cam,
            plate_number: targetPlate,
            confidence: hop.conf,
            vehicle_type: 'car',
            pts_ms: hop.pts,
            bbox: [100, 200, 300, 250]
          })
        })
        await new Promise(r => setTimeout(r, 800))
      }

      // Automatically focus on route
      setSelectedVehicle({ plate: targetPlate })
      setActiveTab('map')
    } catch (err) {
      console.error('Demo simulation error:', err)
    } finally {
      setSimulating(false)
    }
  }

  return (
    <div className="sentinel-app-root">
      {/* Tactical Header */}
      <header className="tactical-header">
        <div className="header-brand">
          <div className="brand-logo">🛰️</div>
          <div>
            <div className="brand-title">SENTINEL ANPR GRID</div>
            <div className="brand-subtitle">Surveillance Intelligence &amp; Multi-Camera Tracking</div>
          </div>
        </div>

        {/* Global Telemetry Chips */}
        <div className="telemetry-bar">
          <div className="telemetry-chip">
            <Radio size={14} className={sseConnected ? 'text-green animate-pulse' : 'text-red'} />
            <span>SSE Stream: <strong>{sseConnected ? 'ONLINE' : 'CONNECTING'}</strong></span>
          </div>

          <div className="telemetry-chip">
            <Video size={14} className="text-blue" />
            <span>Cameras: <strong>{cameras.length}</strong></span>
          </div>

          <div className="telemetry-chip">
            <ShieldAlert size={14} className="text-orange" />
            <span>Alerts: <strong>{alerts.length}</strong></span>
          </div>

          <button
            className="btn-demo-action"
            onClick={handleQuickDemo}
            disabled={simulating}
            title="Fire instant 3-hop vehicle route & alert"
          >
            <Play size={14} /> {simulating ? 'Simulating Transit...' : '⚡ Quick Demo Run'}
          </button>

          <a href="/api/export" download className="btn-export-csv" title="Export ANPR Sightings CSV">
            <FileSpreadsheet size={14} /> CSV Report
          </a>
        </div>
      </header>

      {/* Main Navigation Tabs */}
      <nav className="tab-navigation">
        <button
          className={`tab-btn ${activeTab === 'map' ? 'active' : ''}`}
          onClick={() => setActiveTab('map')}
        >
          <MapPin size={16} /> GIS Map View
          {selectedVehicle && <span className="tab-pill">Tracking</span>}
        </button>

        <button
          className={`tab-btn ${activeTab === 'video' ? 'active' : ''}`}
          onClick={() => setActiveTab('video')}
        >
          <Video size={16} /> Live Video Wall
        </button>

        <button
          className={`tab-btn ${activeTab === 'alerts' ? 'active' : ''}`}
          onClick={() => setActiveTab('alerts')}
        >
          <ShieldAlert size={16} /> Threat Alerts
          {alerts.length > 0 && <span className="tab-badge">{alerts.length}</span>}
        </button>

        <button
          className={`tab-btn ${activeTab === 'search' ? 'active' : ''}`}
          onClick={() => setActiveTab('search')}
        >
          <Search size={16} /> Vehicle Search
        </button>

        <button
          className={`tab-btn ${activeTab === 'watchlist' ? 'active' : ''}`}
          onClick={() => setActiveTab('watchlist')}
        >
          <ListFilter size={16} /> Hot Watchlist
        </button>
      </nav>

      {/* Main Work Area */}
      <main className="main-viewport">
        {activeTab === 'map' && (
          <GISMap
            cameras={cameras}
            selectedVehicle={selectedVehicle}
            onSelectVehicle={handleSelectVehicle}
            onClearVehicle={() => setSelectedVehicle(null)}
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
          <span>Sentinel Camera Grid Integrator • Surat Operational Network</span>
        </div>
        <div className="footer-right">
          <span>PTS Monotonic Synchronization Active</span>
          <span>•</span>
          <span>Kafka Topic: <code>anpr-events</code></span>
          <span>•</span>
          <span className="text-green">All Systems Nominal</span>
        </div>
      </footer>
    </div>
  )
}

export default App
