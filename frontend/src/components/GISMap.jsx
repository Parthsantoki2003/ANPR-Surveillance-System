import React, { useEffect, useState } from 'react'
import { MapContainer, TileLayer, Marker, Popup, Polyline, CircleMarker, useMap } from 'react-leaflet'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { Navigation, Camera, AlertTriangle, X, Car, Radio, MapPin, ShieldAlert } from 'lucide-react'

// Fix default Leaflet icon paths in bundler environments
delete L.Icon.Default.prototype._getIconUrl
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-shadow.png'
})

// Custom camera marker icon (tactical dark theme)
const cameraIcon = new L.DivIcon({
  className: 'custom-cam-marker',
  html: `<div style="background-color: #0284c7; border: 2px solid #ffffff; width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 14px rgba(2, 132, 199, 0.9); cursor: pointer;">
          <span style="font-size: 14px; line-height: 1;">📷</span>
         </div>`,
  iconSize: [30, 30],
  iconAnchor: [15, 15],
  popupAnchor: [0, -15],
})

// Custom tactical radar vehicle icon for live terminal position
const createVehicleLiveIcon = (plate, isThreat) => {
  const bg = isThreat ? '#ef4444' : '#38bdf8'
  const glow = isThreat ? 'rgba(239, 68, 68, 0.8)' : 'rgba(56, 189, 248, 0.8)'
  return new L.DivIcon({
    className: 'custom-vehicle-radar-marker',
    html: `
      <div style="position: relative; display: flex; flex-direction: column; align-items: center;">
        <div style="
          background: #0f172a;
          border: 1px solid ${bg};
          color: ${bg};
          font-family: monospace;
          font-size: 11px;
          font-weight: 800;
          padding: 2px 7px;
          border-radius: 4px;
          white-space: nowrap;
          box-shadow: 0 0 12px ${glow};
          display: flex;
          align-items: center;
          gap: 4px;
        ">
          <span>🚗 ${plate}</span>
          ${isThreat ? '<span style="font-size: 10px;">🚨</span>' : ''}
        </div>
        <div style="
          width: 0;
          height: 0;
          border-left: 5px solid transparent;
          border-right: 5px solid transparent;
          border-top: 5px solid ${bg};
        "></div>
      </div>
    `,
    iconSize: [0, 0],
    iconAnchor: [40, 25],
  })
}

// Controller component to smoothly fly/pan and fit bounds when tracking coordinates update
function MapViewController({ coordinates }) {
  const map = useMap()
  useEffect(() => {
    if (coordinates && coordinates.length > 0) {
      if (coordinates.length === 1) {
        map.flyTo(coordinates[0], 13, { duration: 1.2 })
      } else {
        const bounds = L.latLngBounds(coordinates)
        map.flyToBounds(bounds, { padding: [60, 60], duration: 1.5 })
      }
    }
  }, [coordinates, map])
  return null
}

function CameraMarkerItem({ cam, onSelectVehicle }) {
  const [vehicles, setVehicles] = useState([])
  const [loading, setLoading] = useState(false)

  const loadVehicles = async () => {
    setLoading(true)
    try {
      const res = await fetch(`/api/cameras/${cam.camera_id}/events?limit=10`)
      if (res.ok) {
        const data = await res.json()
        setVehicles(data)
      }
    } catch (e) {
      // ignore
    } finally {
      setLoading(false)
    }
  }

  return (
    <Marker
      position={[cam.latitude, cam.longitude]}
      icon={cameraIcon}
      eventHandlers={{ click: loadVehicles }}
    >
      <Popup className="tactical-popup">
        <div className="popup-content">
          <h4>📷 {cam.name}</h4>

          <div className="popup-cctv-preview">
            <img
              src={`/api/cameras/${cam.camera_id}/live`}
              alt={cam.name}
              className="popup-cctv-img"
              loading="lazy"
            />
            <div className="popup-cctv-live">LIVE • NEURAL ANPR</div>
          </div>

          <div className="popup-meta">
            <p><strong>Camera ID:</strong> <code>{cam.camera_id}</code></p>
            <p><strong>Status:</strong> <span className="text-green">● ONLINE (RTSP)</span></p>
            <p><strong>GPS Location:</strong> {cam.latitude.toFixed(4)}, {cam.longitude.toFixed(4)}</p>
          </div>

          {/* Vehicles Passed List */}
          <div className="popup-vehicles-passed">
            <h5>Real Verified Detections ({vehicles.length}):</h5>
            {loading ? (
              <p className="text-muted" style={{ fontSize: '11px' }}>Querying optical sensor log...</p>
            ) : vehicles.length === 0 ? (
              <p className="text-muted" style={{ fontSize: '11px' }}>Awaiting vehicle passage on stream</p>
            ) : (
              <div className="popup-vehicles-list">
                {vehicles.slice(0, 4).map((v, i) => (
                  <div key={i} className={`popup-vehicle-item ${v.is_threat ? 'item-threat' : ''}`}>
                    <span className="plate-num">{v.plate_number}</span>
                    <span className="vehicle-type">{v.vehicle_type || 'car'}</span>
                    {onSelectVehicle && (
                      <button
                        className="btn-track-mini"
                        onClick={() => onSelectVehicle({ plate: v.plate_number })}
                        title="Track vehicle journey across Gujarat grid"
                      >
                        Track
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </Popup>
    </Marker>
  )
}

function GISMap({ cameras = [], selectedVehicle, onSelectVehicle, onClearVehicle, watchlist = [] }) {
  const [route, setRoute] = useState(null)
  const [cartoKey, setCartoKey] = useState(() => {
    return import.meta.env.VITE_CARTO_API_KEY || localStorage.getItem('carto_api_key') || ''
  })
  const [showKeyModal, setShowKeyModal] = useState(false)
  const [tempKey, setTempKey] = useState(cartoKey)
  const [provider, setProvider] = useState('carto_dark') // carto_dark, carto_light, esri_dark, osm

  // Center on Gujarat Surveillance Grid (Ahmedabad / Junagadh region)
  const defaultCenter = [22.2587, 71.1924]

  useEffect(() => {
    if (selectedVehicle?.plate) {
      fetch(`/api/vehicle/${encodeURIComponent(selectedVehicle.plate)}`)
        .then(res => res.ok ? res.json() : null)
        .then(data => {
          if (data && data.coordinates && data.coordinates.length > 0) {
            setRoute(data)
          } else {
            setRoute(null)
          }
        })
        .catch(() => setRoute(null))
    } else {
      setRoute(null)
    }
  }, [selectedVehicle])

  const saveCartoKey = () => {
    const trimmed = tempKey.trim()
    setCartoKey(trimmed)
    localStorage.setItem('carto_api_key', trimmed)
    setShowKeyModal(false)
  }

  const coordinates = route?.coordinates || []
  const hasRoute = coordinates.length > 0
  const latestCoord = hasRoute ? coordinates[coordinates.length - 1] : null
  const latestHop = hasRoute && route?.camera_sequence ? route.camera_sequence[route.camera_sequence.length - 1] : null
  const isThreat = Boolean(
    route?.is_threat ||
    (watchlist && watchlist.some(w => w.plate_number === selectedVehicle?.plate))
  )

  const getTileConfig = () => {
    const kParam = cartoKey ? `?api_key=${encodeURIComponent(cartoKey)}` : ''
    switch (provider) {
      case 'carto_light':
        return {
          url: `https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png${kParam}`,
          attribution: '&copy; OpenStreetMap &copy; CARTO'
        }
      case 'esri_dark':
        return {
          url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
          attribution: '&copy; Esri &mdash; Esri, DeLorme, NAVTEQ'
        }
      case 'osm':
        return {
          url: 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
          attribution: '&copy; OpenStreetMap contributors'
        }
      case 'carto_dark':
      default:
        return {
          url: `https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png${kParam}`,
          attribution: '&copy; OpenStreetMap &copy; CARTO'
        }
    }
  }

  const tileConfig = getTileConfig()

  return (
    <div className="gis-map-wrapper">
      {/* Top Map Controls Bar */}
      <div className="map-toolbar-overlay">
        <div className="map-provider-select">
          <button
            className={`btn-map-tab ${provider === 'carto_dark' ? 'active' : ''}`}
            onClick={() => setProvider('carto_dark')}
          >
            🛰️ Carto Dark
          </button>
          <button
            className={`btn-map-tab ${provider === 'carto_light' ? 'active' : ''}`}
            onClick={() => setProvider('carto_light')}
          >
            🗺️ Carto Voyager
          </button>
          <button
            className={`btn-map-tab ${provider === 'esri_dark' ? 'active' : ''}`}
            onClick={() => setProvider('esri_dark')}
          >
            🌑 Esri Dark
          </button>
          <button
            className={`btn-map-tab ${provider === 'osm' ? 'active' : ''}`}
            onClick={() => setProvider('osm')}
          >
            🌐 OpenStreetMap
          </button>
        </div>

        <button
          className={`btn-carto-key ${cartoKey ? 'key-active' : ''}`}
          onClick={() => { setTempKey(cartoKey); setShowKeyModal(true) }}
        >
          🔑 {cartoKey ? `CARTO Key: ${cartoKey.slice(0, 8)}…` : 'Set CARTO API Key'}
        </button>
      </div>

      {/* Carto Key Modal */}
      {showKeyModal && (
        <div className="modal-overlay" onClick={() => setShowKeyModal(false)} style={{ zIndex: 3000 }}>
          <div className="modal-card" onClick={e => e.stopPropagation()} style={{ maxWidth: '420px' }}>
            <div className="modal-header">
              <span className="modal-title">🔑 CartoDB API Key</span>
              <button className="btn-icon-ghost" onClick={() => setShowKeyModal(false)}>
                <X size={16} />
              </button>
            </div>
            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <p style={{ fontSize: '12px', color: 'var(--text-secondary)', margin: 0 }}>
                Enter your Carto API key to authorize vector/raster tile requests and lift default rate limits.
              </p>
              <input
                type="text"
                className="form-input"
                placeholder="e.g. carto_key_xxxx..."
                value={tempKey}
                onChange={e => setTempKey(e.target.value)}
                style={{ width: '100%', fontFamily: 'monospace' }}
              />
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px' }}>
                {cartoKey && (
                  <button
                    className="btn-zone"
                    style={{ background: '#7f1d1d', color: '#fca5a5', borderColor: '#ef4444' }}
                    onClick={() => { setTempKey(''); setCartoKey(''); localStorage.removeItem('carto_api_key'); setShowKeyModal(false) }}
                  >
                    Clear Key
                  </button>
                )}
                <button className="btn-zone active" onClick={saveCartoKey}>
                  Save & Apply Key
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Active Route Tracking Overlay Banner */}
      {selectedVehicle && (
        <div className="route-banner">
          <div className="route-banner-info">
            <Navigation className="icon-pulse text-cyan" size={18} />
            <span>
              Tracking Target: <strong>{selectedVehicle.plate}</strong>
              {route ? ` • ${route.sighting_count} Verified Grid Sightings` : ' • Querying Grid History...'}
              {latestHop && ` • Last Position: ${latestHop.name || latestHop.camera_id}`}
            </span>
          </div>
          <button className="btn-close-route" onClick={onClearVehicle}>
            <X size={14} /> Clear Tracking
          </button>
        </div>
      )}

      <MapContainer
        center={hasRoute ? coordinates[0] : defaultCenter}
        zoom={8}
        scrollWheelZoom={true}
        className="leaflet-map"
        style={{ width: '100%', height: '100%', minHeight: '500px' }}
      >
        {/* Dynamic map auto-centering when tracking target updates */}
        <MapViewController coordinates={coordinates} />

        {/* Tactical CartoDB / Provider Basemap Tiles */}
        <TileLayer
          key={tileConfig.url}
          attribution={tileConfig.attribution}
          url={tileConfig.url}
        />

        {/* Camera Markers */}
        {cameras.map(cam => (
          <CameraMarkerItem
            key={cam.id || cam.camera_id}
            cam={cam}
            onSelectVehicle={onSelectVehicle}
          />
        ))}

        {/* Route Polyline & Hop Markers */}
        {hasRoute && (
          <>
            <Polyline
              positions={coordinates}
              pathOptions={{
                color: isThreat ? '#ef4444' : '#38bdf8',
                weight: 5,
                opacity: 0.9,
                dashArray: '10, 8',
              }}
            />

            {coordinates.map((coord, idx) => {
              const hopSeq = route.camera_sequence ? route.camera_sequence[idx] : null
              const isFirst = idx === 0
              const isLast = idx === coordinates.length - 1

              return (
                <CircleMarker
                  key={idx}
                  center={coord}
                  radius={isLast ? 9 : 6}
                  pathOptions={{
                    color: isLast ? (isThreat ? '#ef4444' : '#38bdf8') : '#ffffff',
                    fillColor: isThreat ? '#ef4444' : '#38bdf8',
                    fillOpacity: 1,
                  }}
                >
                  <Popup className="tactical-popup">
                    <div className="popup-content">
                      <h4>
                        {isFirst ? '🟢 Sighting Origin (#1)' : isLast ? '🔴 Latest Intercept' : `🔵 Sighting Hop #${idx + 1}`}
                      </h4>
                      <p><strong>Camera:</strong> {hopSeq?.name || hopSeq?.camera_id || 'Camera Node'}</p>
                      <p><strong>Coordinates:</strong> {coord[0].toFixed(4)}, {coord[1].toFixed(4)}</p>
                      <p><strong>Timestamp:</strong> {hopSeq?.detected_at ? new Date(hopSeq.detected_at).toLocaleTimeString() : 'N/A'}</p>
                    </div>
                  </Popup>
                </CircleMarker>
              )
            })}

            {/* Live Radar Beacon on Latest Position */}
            {latestCoord && (
              <Marker
                position={latestCoord}
                icon={createVehicleLiveIcon(selectedVehicle.plate, isThreat)}
                zIndexOffset={1000}
              >
                <Popup className="tactical-popup">
                  <div className="popup-content">
                    <h4>📡 LIVE INTERCEPT: {selectedVehicle.plate}</h4>
                    <p><strong>Camera:</strong> {latestHop?.name || latestHop?.camera_id}</p>
                    <p><strong>GPS Location:</strong> {latestCoord[0].toFixed(4)}, {latestCoord[1].toFixed(4)}</p>
                    <p><strong>Intercept Status:</strong> <span className="text-green">● ACTIVELY TRACKED</span></p>
                  </div>
                </Popup>
              </Marker>
            )}
          </>
        )}
      </MapContainer>
    </div>
  )
}

export default GISMap
