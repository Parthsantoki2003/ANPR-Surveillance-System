import React, { useState } from 'react'
import { Video, ShieldCheck, RefreshCw, Radio, ExternalLink } from 'lucide-react'

function VideoWall({ cameras = [] }) {
  const [selectedZone, setSelectedZone] = useState('ALL')

  const zones = ['ALL', ...new Set(cameras.map(c => c.zone_id).filter(Boolean))]
  const filteredCameras = selectedZone === 'ALL'
    ? cameras
    : cameras.filter(c => c.zone_id === selectedZone)

  return (
    <div className="videowall-container">
      <div className="videowall-header">
        <div className="header-left">
          <h2><Video size={22} /> Surveillance Video Wall</h2>
          <span className="subtitle">Real-time low latency WebRTC WHEP & HLS camera feeds</span>
        </div>

        {/* Zone Selector */}
        <div className="zone-filters">
          <span>Filter Zone:</span>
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
      </div>

      <div className="video-grid">
        {filteredCameras.map(cam => (
          <div key={cam.id || cam.camera_id} className="camera-card">
            <div className="camera-card-header">
              <div className="cam-title">
                <Radio size={16} className="text-blue animate-pulse" />
                <strong>{cam.name}</strong>
              </div>
              <span className="badge-zone">{cam.zone_id}</span>
            </div>

            {/* Video Player Box */}
            <div className="video-viewport">
              {cam.whep_url ? (
                <div className="stream-player">
                  {/* WHEP WebRTC Player Simulation/Viewer */}
                  <iframe
                    src={cam.whep_url}
                    title={cam.name}
                    className="whep-iframe"
                    sandbox="allow-scripts allow-same-origin"
                    loading="lazy"
                  />
                  <div className="live-overlay">
                    <span className="live-dot"></span> LIVE • WHEP &lt;200ms
                  </div>
                </div>
              ) : (
                <div className="stream-placeholder">
                  <Video size={36} className="text-muted" />
                  <p>Stream Active (TCP)</p>
                  <small>{cam.camera_id}</small>
                </div>
              )}
            </div>

            <div className="camera-card-footer">
              <div className="cam-meta">
                <span className="meta-item">ID: <code>{cam.camera_id}</code></span>
                <span className="meta-item text-green">● Active (TCP)</span>
              </div>
              {cam.hls_url && (
                <a
                  href={cam.hls_url}
                  target="_blank"
                  rel="noreferrer"
                  className="link-hls"
                  title="Open HLS CDN Stream"
                >
                  HLS <ExternalLink size={12} />
                </a>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export default VideoWall
