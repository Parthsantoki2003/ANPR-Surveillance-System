import React, { useEffect, useState } from 'react'
import { MapContainer, TileLayer, Marker, Popup, Polyline, CircleMarker, useMap } from 'react-leaflet'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { Navigation, Camera, AlertTriangle, X, Car, Radio, MapPin, ShieldAlert } from 'lucide-react'
import { RealTimeAICanvasPlayer } from './VideoWall'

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
  html: `<div style="background-color: #4f46e5; border: 2px solid #ffffff; width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 14px rgba(2, 132, 199, 0.9); cursor: pointer;">
          <span style="font-size: 14px; line-height: 1;">📷</span>
         </div>`,
  iconSize: [30, 30],
  iconAnchor: [15, 15],
  popupAnchor: [0, -15],
})

// Custom tactical radar vehicle icon for live terminal position
const createVehicleLiveIcon = (plate, isThreat) => {
  const bg = isThreat ? '#ef4444' : '#818cf8'
  const glow = isThreat ? 'rgba(239, 68, 68, 0.8)' : 'rgba(129, 140, 248, 0.8)'
  return new L.DivIcon({
    className: 'custom-vehicle-radar-marker',
    html: `
      <div style="position: relative; display: flex; flex-direction: column; align-items: center;">
        <div style="
          background: #12151c;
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

// Controller component to force Leaflet size recalculation and smoothly fly/pan when tracking coordinates update
function MapViewController({ coordinates, cameras, provider, cartoKey }) {
  const map = useMap()
  const initializedBoundsRef = React.useRef(false)

  useEffect(() => {
    if (!map) return
    const invalidate = () => {
      try {
        map.invalidateSize({ animate: false })
      } catch (e) {
        // ignore
      }
    }

    invalidate()
    const t1 = setTimeout(invalidate, 60)
    const t2 = setTimeout(invalidate, 220)
    const t3 = setTimeout(invalidate, 600)

    let ro = null
    const container = map.getContainer()
    if (container && typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(() => invalidate())
      ro.observe(container)
    }

    return () => {
      clearTimeout(t1)
      clearTimeout(t2)
      clearTimeout(t3)
      if (ro) ro.disconnect()
    }
  }, [map, provider, cartoKey])

  useEffect(() => {
    if (!map) return
    map.invalidateSize({ animate: false })

    if (coordinates && coordinates.length > 0) {
      if (coordinates.length === 1) {
        map.flyTo(coordinates[0], 13, { duration: 1.1 })
      } else {
        const bounds = L.latLngBounds(coordinates)
        map.flyToBounds(bounds, { padding: [60, 60], duration: 1.3 })
      }
    } else if (!initializedBoundsRef.current && cameras && cameras.length > 0) {
      const validCoords = cameras
        .filter(c => Number.isFinite(Number(c.latitude)) && Number.isFinite(Number(c.longitude)))
        .map(c => [Number(c.latitude), Number(c.longitude)])
      if (validCoords.length > 1) {
        initializedBoundsRef.current = true
        const bounds = L.latLngBounds(validCoords)
        map.fitBounds(bounds, { padding: [45, 45], maxZoom: 10 })
      }
    }
  }, [coordinates, cameras, map])

  return null
}

function CameraMarkerItem({ cam, onSelectVehicle }) {
  const [vehicles, setVehicles] = useState([])
  const [loading, setLoading] = useState(false)
  const [popupOpen, setPopupOpen] = useState(false)

  const lat = Number(cam.latitude)
  const lng = Number(cam.longitude)
  if (!Number.isFinite(lat) || !Number.isFinite(lng)) return null

  const loadVehicles = async () => {
    setPopupOpen(true)
    setLoading(true)
    try {
      const res = await fetch(`http://127.0.0.1:8000/api/cameras/${cam.camera_id}/events?limit=10`)
      if (res.ok) {
        const data = await res.json()
        setVehicles(Array.isArray(data) ? data : [])
      }
    } catch (e) {
      // ignore
    } finally {
      setLoading(false)
    }
  }

  return (
    <Marker
      position={[lat, lng]}
      icon={cameraIcon}
      eventHandlers={{
        click: loadVehicles,
        popupopen: () => setPopupOpen(true),
        popupclose: () => setPopupOpen(false),
      }}
    >
      <Popup className="tactical-popup" minWidth={280} maxWidth={310}>
        <div className="popup-content">
          <h4>📷 {cam.name}</h4>

          <div className="popup-cctv-preview" style={{ width: '276px', height: '156px' }}>
            {popupOpen ? (
              <RealTimeAICanvasPlayer
                cameraId={cam.camera_id}
                cameraName={cam.name}
                showAI={true}
                events={vehicles}
                className="popup-cctv-img"
              />
            ) : null}
            <div className="popup-cctv-live">LIVE WEBRTC • YOLOv8 CUDA</div>
          </div>

          <div className="popup-meta">
            <p><strong>Camera ID:</strong> <code>{cam.camera_id}</code></p>
            <p><strong>Status:</strong> <span className="text-green">● ONLINE (LIVE STREAM)</span></p>
            <p><strong>GPS Location:</strong> {lat.toFixed(4)}, {lng.toFixed(4)}</p>
          </div>

          {/* Vehicles Passed List */}
          <div className="popup-vehicles-passed">
            <h5>Real Verified Detections ({vehicles.length}):</h5>
            {loading ? (
              <p className="text-muted" style={{ fontSize: '11px' }}>Querying optical sensor log...</p>
            ) : vehicles.length === 0 ? (
              <p className="text-muted" style={{ fontSize: '11px' }}>Live YOLOv8 classifier monitoring stream</p>
            ) : (
              <div className="popup-vehicles-list">
                {vehicles.slice(0, 4).map((v, i) => (
                  <div key={i} className={`popup-vehicle-item ${v.is_threat ? 'item-threat' : ''}`}>
                    <span className="plate-num">{v.plate_number}</span>
                    <span className="vehicle-type">{(v.vehicle_type || 'car').toUpperCase()}</span>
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

function GISMap({ cameras = [], events = [], selectedVehicle, onSelectVehicle, onClearVehicle, watchlist = [] }) {
  const [route, setRoute] = useState(null)
  const [cartoKey, setCartoKey] = useState(() => {
    return (
      import.meta.env.VITE_CARTO_API_KEY ||
      import.meta.env.CARTO_API_KEY ||
      localStorage.getItem('carto_api_key') ||
      ''
    )
  })
  const [useCleanCartoUrl, setUseCleanCartoUrl] = useState(false)
  const [showKeyModal, setShowKeyModal] = useState(false)
  const [tempKey, setTempKey] = useState(cartoKey)
  const [provider, setProvider] = useState('carto_dark') // carto_dark, carto_light, esri_dark, osm

  // Center on Gujarat Surveillance Grid (Ahmedabad / Gandhinagar / Junagadh / Rajkot region)
  const defaultCenter = [22.3039, 71.6000]

  useEffect(() => {
    if (selectedVehicle?.plate) {
      fetch(`http://127.0.0.1:8000/api/vehicle/${encodeURIComponent(selectedVehicle.plate)}`)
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
    setUseCleanCartoUrl(false)
    if (trimmed) {
      localStorage.setItem('carto_api_key', trimmed)
    } else {
      localStorage.removeItem('carto_api_key')
    }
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

  // Map camera_id -> coordinates for plotting live vehicle events on the map
  const camLookup = React.useMemo(() => {
    const m = {}
    cameras.forEach(c => {
      if (c.camera_id && Number.isFinite(Number(c.latitude)) && Number.isFinite(Number(c.longitude))) {
        m[c.camera_id] = [Number(c.latitude), Number(c.longitude), c.name]
      }
    })
    return m
  }, [cameras])

  // Latest unique live vehicle sightings across cameras
  const liveMapSightings = React.useMemo(() => {
    if (!Array.isArray(events) || events.length === 0) return []
    const seen = new Set()
    const out = []
    for (const ev of events) {
      if (!ev.plate_number || seen.has(ev.plate_number)) continue
      const cInfo = camLookup[ev.camera_id]
      if (!cInfo) continue
      seen.add(ev.plate_number)
      // Slight deterministic offset per vehicle so multiple vehicles at the same camera are all visible
      const hash = ev.plate_number.split('').reduce((a, b) => a + b.charCodeAt(0), 0)
      const dLat = ((hash % 7) - 3) * 0.0045
      const dLng = (((hash >> 3) % 7) - 3) * 0.0045
      out.push({
        plate: ev.plate_number,
        vehicle_type: (ev.vehicle_type || 'car').toUpperCase(),
        is_threat: Boolean(ev.is_threat),
        camera_id: ev.camera_id,
        camera_name: cInfo[2] || ev.camera_id,
        position: [cInfo[0] + dLat, cInfo[1] + dLng],
        detected_at: ev.detected_at,
      })
      if (out.length >= 12) break
    }
    return out
  }, [events, camLookup])

  const getTileConfig = () => {
    // If user pasted a full custom tile URL template containing {z}/{x}/{y}
    if (cartoKey && cartoKey.startsWith('http') && cartoKey.includes('{z}')) {
      return {
        url: cartoKey,
        subdomains: 'abcd',
        attribution: '&copy; OpenStreetMap &copy; CARTO',
      }
    }

    const shouldAppendKey = cartoKey && !useCleanCartoUrl && cartoKey.length < 128
    const kParam = shouldAppendKey ? `?api_key=${encodeURIComponent(cartoKey)}` : ''

    switch (provider) {
      case 'carto_light':
        return {
          url: `https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png${kParam}`,
          subdomains: 'abcd',
          attribution: '&copy; OpenStreetMap &copy; CARTO',
        }
      case 'esri_dark':
        return {
          url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
          subdomains: 'abc',
          attribution: '&copy; Esri &mdash; Esri, DeLorme, NAVTEQ',
        }
      case 'osm':
        return {
          url: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
          subdomains: 'abc',
          attribution: '&copy; OpenStreetMap contributors',
        }
      case 'carto_dark':
      default:
        return {
          url: `https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png${kParam}`,
          subdomains: 'abcd',
          attribution: '&copy; OpenStreetMap &copy; CARTO',
        }
    }
  }

  const tileConfig = getTileConfig()
  const isDarkBasemap = provider === 'carto_dark' || provider === 'esri_dark'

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
          🔑 {cartoKey ? `CARTO Key Active (${cartoKey.slice(0, 8)}…)` : 'Set CARTO API Key'}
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
                    onClick={() => { setTempKey(''); setCartoKey(''); setUseCleanCartoUrl(false); localStorage.removeItem('carto_api_key'); setShowKeyModal(false) }}
                  >
                    Clear Key
                  </button>
                )}
                <button className="btn-zone active" onClick={saveCartoKey}>
                  Save &amp; Apply Key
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
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
      >
        {/* Dynamic map size invalidation & auto-centering */}
        <MapViewController
          coordinates={coordinates}
          cameras={cameras}
          provider={provider}
          cartoKey={cartoKey}
        />

        {/* Resilient Base Layer 1: Always-on OpenStreetMap layer (dark-filtered in dark modes) so map NEVER goes blank */}
        <TileLayer
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution="&copy; OpenStreetMap contributors"
          className={isDarkBasemap ? 'leaflet-tile-dark-fallback' : ''}
        />

        {/* Primary Tactical CartoDB / Provider Basemap Tiles */}
        {provider !== 'osm' && (
          <TileLayer
            key={tileConfig.url}
            url={tileConfig.url}
            subdomains={tileConfig.subdomains || 'abcd'}
            attribution={tileConfig.attribution}
            eventHandlers={{
              tileerror: () => {
                if (cartoKey && !useCleanCartoUrl) {
                  setUseCleanCartoUrl(true)
                }
              },
            }}
          />
        )}

        {/* Camera Markers */}
        {cameras.map(cam => (
          <CameraMarkerItem
            key={cam.id || cam.camera_id}
            cam={cam}
            onSelectVehicle={onSelectVehicle}
          />
        ))}

        {/* Live Detected Vehicle Radar Markers across Gujarat Grid */}
        {!hasRoute && liveMapSightings.map((item) => (
          <Marker
            key={`live-veh-${item.plate}`}
            position={item.position}
            icon={createVehicleLiveIcon(`${item.plate} [${item.vehicle_type}]`, item.is_threat)}
            zIndexOffset={800}
          >
            <Popup className="tactical-popup">
              <div className="popup-content">
                <h4>🚗 LIVE DETECTION: {item.plate}</h4>
                <p><strong>Classification:</strong> {item.vehicle_type}</p>
                <p><strong>Sensor Node:</strong> {item.camera_name}</p>
                <p><strong>Status:</strong> <span className={item.is_threat ? 'text-red' : 'text-green'}>{item.is_threat ? '🚨 WATCHLIST THREAT' : '● VERIFIED'}</span></p>
                {onSelectVehicle && (
                  <button
                    className="btn-track-mini"
                    style={{ marginTop: '6px', width: '100%' }}
                    onClick={() => onSelectVehicle({ plate: item.plate })}
                  >
                    Track Full Route on Map
                  </button>
                )}
              </div>
            </Popup>
          </Marker>
        ))}

        {/* Route Polyline & Hop Markers */}
        {hasRoute && (
          <>
            <Polyline
              positions={coordinates}
              pathOptions={{
                color: isThreat ? '#ef4444' : '#818cf8',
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
                    color: isLast ? (isThreat ? '#ef4444' : '#818cf8') : '#ffffff',
                    fillColor: isThreat ? '#ef4444' : '#818cf8',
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
