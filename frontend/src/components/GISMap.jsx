import React, { useEffect, useState } from 'react'
import { MapContainer, TileLayer, Marker, Popup, Polyline, CircleMarker } from 'react-leaflet'
import L from 'leaflet'
import { Navigation, Camera, AlertTriangle, X, Car, RefreshCw } from 'lucide-react'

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
  html: `<div style="background-color: #0284c7; border: 2px solid #ffffff; width: 28px; height: 28px; border-radius: 50%; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 12px rgba(2, 132, 199, 0.9); cursor: pointer;">
          <span style="font-size: 14px;">📹</span>
         </div>`,
  iconSize: [28, 28],
  iconAnchor: [14, 14],
  popupAnchor: [0, -14],
})

function CameraMarkerItem({ cam, onSelectVehicle }) {
  const [vehicles, setVehicles] = useState([])
  const [loading, setLoading] = useState(false)
  const [showVehicles, setShowVehicles] = useState(false)

  const loadVehicles = async () => {
    setLoading(true)
    setShowVehicles(true)
    try {
      const res = await fetch(`/api/cameras/${cam.camera_id}/events?limit=20`)
      if (res.ok) {
        const data = await res.json()
        setVehicles(data)
      }
    } catch (e) {
      console.error(e)
    } finally {
      setLoading(false)
    }
  }

  return (
    <Marker position={[cam.latitude, cam.longitude]} icon={cameraIcon}>
      <Popup className="tactical-popup">
        <div className="popup-content popup-enhanced">
          <div className="popup-header">
            <h4>📹 {cam.name}</h4>
            <span className="badge-zone">{cam.zone_id}</span>
          </div>

          {/* Live CCTV Video Preview Thumbnail */}
          <div className="popup-cctv-box">
            <img
              src={`/api/cameras/${cam.camera_id}/live`}
              alt={cam.name}
              className="popup-cctv-img"
              loading="lazy"
            />
            <div className="popup-cctv-live">LIVE FEED</div>
          </div>

          <div className="popup-meta">
            <p><strong>Camera ID:</strong> <code>{cam.camera_id}</code></p>
            <p><strong>Status:</strong> <span className={cam.status === 'active' ? 'text-green' : 'text-red'}>● {cam.status.toUpperCase()}</span></p>
            <p><strong>GPS:</strong> {cam.latitude.toFixed(4)}, {cam.longitude.toFixed(4)}</p>
          </div>

          {/* Vehicle Check Button */}
          <div className="popup-actions">
            <button
              className="btn-popup-vehicles"
              onClick={loadVehicles}
              disabled={loading}
            >
              <Car size={13} /> {loading ? 'Loading...' : `Check Vehicles Passed`}
            </button>
          </div>

          {/* Vehicles Passed List */}
          {showVehicles && (
            <div className="popup-vehicles-list">
              <div className="list-title">
                <span>Recent Detections ({vehicles.length})</span>
                <button className="btn-icon" onClick={loadVehicles} title="Refresh"><RefreshCw size={11} /></button>
              </div>

              {vehicles.length === 0 ? (
                <p className="no-vehicles-note">No vehicles recorded yet at this camera.</p>
              ) : (
                <div className="vehicles-scroll">
                  {vehicles.map((v, i) => (
                    <div key={i} className="vehicle-row">
                      <div>
                        <span className="plate-pill-mini">{v.plate_number}</span>
                        <span className="vehicle-type-mini">{v.vehicle_type || 'car'}</span>
                      </div>
                      <div className="row-right">
                        <span className="time-mini">{v.detected_at ? new Date(v.detected_at).toLocaleTimeString() : 'N/A'}</span>
                        <button
                          className="btn-track-mini"
                          onClick={() => onSelectVehicle && onSelectVehicle({ plate: v.plate_number })}
                          title="Plot this vehicle's route"
                        >
                          <Navigation size={11} /> Track
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </Popup>
    </Marker>
  )
}

function GISMap({ cameras = [], selectedVehicle, onSelectVehicle, onClearVehicle }) {
  const [route, setRoute] = useState(null)
  const [loading, setLoading] = useState(false)

  // Default center on Surat City Surveillance Grid
  const defaultCenter = [21.1784, 72.8256]

  useEffect(() => {
    if (selectedVehicle?.plate) {
      fetchRoute(selectedVehicle.plate)
    } else {
      setRoute(null)
    }
  }, [selectedVehicle])

  const fetchRoute = async (plate) => {
    setLoading(true)
    try {
      const res = await fetch(`/api/vehicle/${encodeURIComponent(plate)}`)
      if (res.ok) {
        const data = await res.json()
        setRoute(data)
      } else {
        setRoute(null)
      }
    } catch (err) {
      console.error('Failed to fetch vehicle route:', err)
      setRoute(null)
    } finally {
      setLoading(false)
    }
  }

  const coordinates = route?.coordinates || []
  const hasRoute = coordinates.length > 0

  return (
    <div className="gis-map-wrapper">
      {/* Route Control Header Overlay */}
      {selectedVehicle?.plate && (
        <div className="route-banner">
          <div className="route-banner-info">
            <Navigation className="icon-pulse" size={18} />
            <span>
              Tracking Route: <strong>{selectedVehicle.plate}</strong>
              {route && ` • ${route.sighting_count} Sighting Hops Across Grid`}
            </span>
          </div>
          <button className="btn-close-route" onClick={onClearVehicle}>
            <X size={16} /> Clear Track
          </button>
        </div>
      )}

      <MapContainer
        center={hasRoute ? coordinates[0] : defaultCenter}
        zoom={13}
        scrollWheelZoom={true}
        className="leaflet-map"
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />

        {/* Interactive Camera Markers with Sightings Inspector */}
        {cameras.map((cam) => (
          <CameraMarkerItem
            key={cam.id || cam.camera_id}
            cam={cam}
            onSelectVehicle={onSelectVehicle}
          />
        ))}

        {/* Vehicle Trajectory Polyline */}
        {hasRoute && (
          <>
            <Polyline
              positions={coordinates}
              pathOptions={{
                color: '#38bdf8',
                weight: 5,
                opacity: 0.9,
                dashArray: '10, 8',
              }}
            />

            {/* Individual Sighting Hop Markers */}
            {coordinates.map((coord, idx) => {
              const isFirst = idx === 0
              const isLast = idx === coordinates.length - 1
              const pinColor = isFirst ? '#22c55e' : isLast ? '#ef4444' : '#38bdf8'
              const hopSeq = route?.camera_sequence?.[idx]

              return (
                <CircleMarker
                  key={`hop-${idx}`}
                  center={coord}
                  radius={isFirst || isLast ? 11 : 7}
                  pathOptions={{
                    color: '#ffffff',
                    fillColor: pinColor,
                    fillOpacity: 0.95,
                    weight: 2,
                  }}
                >
                  <Popup className="tactical-popup">
                    <div className="popup-content">
                      <h4>
                        {isFirst ? '🟢 Origin Sighting (#1)' : isLast ? '🔴 Terminal Intercept' : `🔵 Sighting Hop #${idx + 1}`}
                      </h4>
                      <p><strong>Camera:</strong> {hopSeq?.name || hopSeq?.camera_id || 'Unknown'}</p>
                      <p><strong>Timestamp:</strong> {hopSeq?.detected_at ? new Date(hopSeq.detected_at).toLocaleTimeString() : 'N/A'}</p>
                      <p><strong>PTS Offset:</strong> {hopSeq?.pts_ms || 0} ms</p>
                    </div>
                  </Popup>
                </CircleMarker>
              )
            })}
          </>
        )}
      </MapContainer>
    </div>
  )
}

export default GISMap
