import React, { useEffect, useState } from 'react'
import { MapContainer, TileLayer, Marker, Popup, Polyline, CircleMarker } from 'react-leaflet'
import L from 'leaflet'
import { Navigation, Camera, AlertTriangle, X } from 'lucide-react'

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
  html: `<div style="background-color: #0284c7; border: 2px solid #ffffff; width: 26px; height: 26px; border-radius: 50%; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 10px rgba(2, 132, 199, 0.8);">
          <span style="font-size: 13px;">📹</span>
         </div>`,
  iconSize: [26, 26],
  iconAnchor: [13, 13],
  popupAnchor: [0, -13],
})

function GISMap({ cameras = [], selectedVehicle, onClearVehicle }) {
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
              {route && ` • ${route.sighting_count} Sighting Hops`}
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

        {/* Camera Markers */}
        {cameras.map((cam) => (
          <Marker
            key={cam.id || cam.camera_id}
            position={[cam.latitude, cam.longitude]}
            icon={cameraIcon}
          >
            <Popup className="tactical-popup">
              <div className="popup-content">
                <h4>📹 {cam.name}</h4>
                <p><strong>ID:</strong> {cam.camera_id}</p>
                <p><strong>Zone:</strong> <span className="badge-zone">{cam.zone_id}</span></p>
                <p><strong>Status:</strong> <span className={cam.status === 'active' ? 'text-green' : 'text-red'}>{cam.status.toUpperCase()}</span></p>
                <p><strong>Coordinates:</strong> {cam.latitude.toFixed(4)}, {cam.longitude.toFixed(4)}</p>
              </div>
            </Popup>
          </Marker>
        ))}

        {/* Vehicle Trajectory Polyline */}
        {hasRoute && (
          <>
            <Polyline
              positions={coordinates}
              pathOptions={{
                color: '#38bdf8',
                weight: 5,
                opacity: 0.85,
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
                  radius={isFirst || isLast ? 10 : 6}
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
                      <p><strong>PTS:</strong> {hopSeq?.pts_ms || 0} ms</p>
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
