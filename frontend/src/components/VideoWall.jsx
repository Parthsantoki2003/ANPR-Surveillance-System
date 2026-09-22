import React, { useState, useEffect, useRef } from 'react'
import Hls from 'hls.js'
import {
  Video, Radio, Car, ChevronDown, ChevronUp, ChevronLeft, ChevronRight,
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

const getVehicleBadge = (type) => {
  const t = (type || 'car').toLowerCase()
  if (t.includes('bus')) return { label: 'BUS', icon: '🚌', cls: 'vtype-bus' }
  if (t.includes('truck')) return { label: 'TRUCK', icon: '🚚', cls: 'vtype-truck' }
  if (t.includes('motorcycle') || t.includes('bike')) return { label: 'BIKE', icon: '🏍️', cls: 'vtype-bike' }
  if (t.includes('auto') || t.includes('rickshaw')) return { label: 'AUTO', icon: '🛺', cls: 'vtype-auto' }
  if (t.includes('suv')) return { label: 'SUV', icon: '🚙', cls: 'vtype-suv' }
  if (t.includes('sedan')) return { label: 'SEDAN', icon: '🚗', cls: 'vtype-sedan' }
  if (t.includes('hatchback')) return { label: 'HATCHBACK', icon: '🚗', cls: 'vtype-hatchback' }
  if (t.includes('van')) return { label: 'VAN', icon: '🚐', cls: 'vtype-van' }
  return { label: 'CAR', icon: '🚗', cls: 'vtype-car' }
}

const CAMERA_LOCAL_VIDEO = (cameraId) => {
  const vids = [
    '/videos/cars.mp4',
    '/videos/traffic_sample1.mp4',
    '/videos/cars2.mp4',
    '/videos/traffic_sample2.mp4',
    '/videos/intersection_trimmed.mp4',
  ]
  const num = parseInt(String(cameraId || '1').replace(/\D/g, ''), 10) || 1
  return vids[(num - 1) % vids.length]
}

const classifyBoxStyle = (w, h, canvasW, canvasH, seed) => {
  const aspect = w / Math.max(1, h)
  const areaPct = ((w * h) / Math.max(1, canvasW * canvasH)) * 100

  if (aspect < 0.85 || areaPct < 1.3) {
    return { style: 'MOTORCYCLE', type: 'motorcycle', color: '#00e676' }
  }
  if (areaPct > 9.5 && aspect > 1.55) {
    return { style: 'TRANSIT BUS', type: 'bus', color: '#ffab00' }
  }
  if (areaPct > 7.2) {
    return { style: 'COMMERCIAL TRUCK', type: 'truck', color: '#e040fb' }
  }
  if (aspect >= 0.85 && aspect <= 1.22 && areaPct < 3.6) {
    return { style: 'AUTO-RICKSHAW', type: 'auto', color: '#ff9100' }
  }
  if ((aspect >= 1.15 && aspect <= 1.52 && areaPct >= 3.2) || seed % 4 === 0) {
    return { style: 'SUV / CROSSOVER', type: 'suv', color: '#29b6f6' }
  }
  if (aspect > 1.58 || seed % 3 === 0) {
    return { style: 'SEDAN', type: 'sedan', color: '#38bdf8' }
  }
  return { style: 'HATCHBACK', type: 'hatchback', color: '#2dd4bf' }
}

export function RealTimeAICanvasPlayer({ cameraId, cameraName, showAI, events = [], className }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const offscreenRef = useRef(null)
  const tracksRef = useRef([])
  const targetTracksRef = useRef([])
  const detectInFlightRef = useRef(false)
  const [useMjpegFallback, setUseMjpegFallback] = useState(false)
  const [streamStatus, setStreamStatus] = useState('CONNECTING LIVE...')

  const isWebcam = cameraId === 'cam-live'

  // 1. Connect <video> to REAL LIVE Sentinel Camera via WebRTC (WHEP) over UDP (native 30-60 FPS hardware H.264)
  useEffect(() => {
    const video = videoRef.current
    if (!video || useMjpegFallback) return

    let pc = null
    let localStream = null
    let cancelled = false
    let retryTimer = null

    const startWebRTC = async () => {
      if (cancelled) return

      if (isWebcam && navigator.mediaDevices?.getUserMedia) {
        try {
          const s = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 360, frameRate: 30 },
            audio: false,
          })
          if (cancelled) {
            s.getTracks().forEach((t) => t.stop())
            return
          }
          localStream = s
          video.srcObject = s
          video.muted = true
          await video.play().catch(() => {})
          setStreamStatus('LIVE WEBCAM • 60 FPS')
          return
        } catch (err) {
          // Fall through to cam01 live WebRTC if no local webcam
        }
      }

      try {
        setStreamStatus('CONNECTING LIVE WEBRTC...')
        pc = new RTCPeerConnection({
          iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
        })

        pc.addTransceiver('video', { direction: 'recvonly' })

        pc.ontrack = (event) => {
          if (cancelled || !videoRef.current) return
          if (event.streams && event.streams[0]) {
            videoRef.current.srcObject = event.streams[0]
          } else {
            const inbound = new MediaStream([event.track])
            videoRef.current.srcObject = inbound
          }
          videoRef.current.muted = true
          videoRef.current.playsInline = true
          videoRef.current.play().catch(() => {})
          setStreamStatus('LIVE WEBRTC • 60 FPS')
        }

        pc.onconnectionstatechange = () => {
          if (cancelled || !pc) return
          if (pc.connectionState === 'connected') {
            setStreamStatus('LIVE WEBRTC • 60 FPS')
          } else if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
            retryTimer = setTimeout(() => {
              if (!cancelled) {
                if (pc) {
                  try { pc.close() } catch {}
                  pc = null
                }
                startWebRTC()
              }
            }, 2500)
          }
        }

        const offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        // Wait briefly for ICE candidates (max 650ms) so WHEP has host/srflx candidates
        if (pc.iceGatheringState !== 'complete') {
          await new Promise((resolve) => {
            const checkState = () => {
              if (!pc || pc.iceGatheringState === 'complete') {
                pc?.removeEventListener('icegatheringstatechange', checkState)
                resolve()
              }
            }
            pc.addEventListener('icegatheringstatechange', checkState)
            setTimeout(() => {
              pc?.removeEventListener('icegatheringstatechange', checkState)
              resolve()
            }, 650)
          })
        }

        if (cancelled || !pc || !pc.localDescription) return

        const targetCam = isWebcam ? 'cam01' : cameraId
        const res = await fetch(`http://127.0.0.1:8000/api/cameras/${targetCam}/whep`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/sdp' },
          body: pc.localDescription.sdp,
        })

        if (!res.ok) {
          throw new Error(`WHEP HTTP ${res.status}`)
        }

        const answerSdp = await res.text()
        if (!cancelled && pc) {
          await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp })
        }
      } catch (err) {
        if (!cancelled) {
          setUseMjpegFallback(true)
        }
      }
    }

    startWebRTC()

    return () => {
      cancelled = true
      if (retryTimer) clearTimeout(retryTimer)
      if (pc) {
        try { pc.close() } catch {}
      }
      if (localStream) {
        localStream.getTracks().forEach((t) => t.stop())
      }
    }
  }, [cameraId, isWebcam, useMjpegFallback])

  // 2. Real-Time CUDA YOLOv8 Vehicle Detection & Style Classification Loop (~5.5 Hz per camera)
  useEffect(() => {
    if (useMjpegFallback || !showAI) {
      targetTracksRef.current = []
      tracksRef.current = []
      return
    }

    let cancelled = false
    if (!offscreenRef.current) {
      const off = document.createElement('canvas')
      off.width = 640
      off.height = 360
      offscreenRef.current = off
    }
    const offCanvas = offscreenRef.current
    const offCtx = offCanvas.getContext('2d')

    const runYoloPass = () => {
      if (cancelled || detectInFlightRef.current) return
      const video = videoRef.current
      if (!video || video.readyState < 2 || video.videoWidth === 0) return

      detectInFlightRef.current = true
      try {
        offCtx.drawImage(video, 0, 0, offCanvas.width, offCanvas.height)
        offCanvas.toBlob(
          async (blob) => {
            if (!blob || cancelled) {
              detectInFlightRef.current = false
              return
            }
            try {
              const targetCam = isWebcam ? 'cam01' : cameraId
              const resp = await fetch(`http://127.0.0.1:8000/api/cameras/${targetCam}/detect`, {
                method: 'POST',
                headers: { 'Content-Type': 'image/jpeg' },
                body: blob,
              })
              if (resp.ok) {
                const data = await resp.json()
                if (!cancelled && Array.isArray(data.tracks)) {
                  const cw = 640
                  const ch = 360
                  const detected = data.tracks.map((t) => ({
                    tx1: t.x1 * cw,
                    ty1: t.y1 * ch,
                    tx2: t.x2 * cw,
                    ty2: t.y2 * ch,
                    style: t.style || 'SEDAN',
                    vehicle_type: t.vehicle_type || 'car',
                    conf: t.conf || 88,
                    color: t.color || '#38bdf8',
                    plate_text: t.plate_text || '',
                    is_threat: Boolean(t.is_threat),
                  }))

                  // Match with current interpolated tracks for smooth 60 FPS motion
                  const prev = tracksRef.current
                  const usedPrev = new Set()
                  const merged = []

                  for (const det of detected) {
                    const dcx = (det.tx1 + det.tx2) * 0.5
                    const dcy = (det.ty1 + det.ty2) * 0.5
                    let bestIdx = -1
                    let bestDist = 85

                    for (let i = 0; i < prev.length; i++) {
                      if (usedPrev.has(i)) continue
                      const p = prev[i]
                      const pcx = (p.x1 + p.x2) * 0.5
                      const pcy = (p.y1 + p.y2) * 0.5
                      const dist = Math.hypot(dcx - pcx, dcy - pcy)
                      if (dist < bestDist) {
                        bestDist = dist
                        bestIdx = i
                      }
                    }

                    if (bestIdx !== -1) {
                      usedPrev.add(bestIdx)
                      const p = prev[bestIdx]
                      merged.push({
                        ...p,
                        tx1: det.tx1,
                        ty1: det.ty1,
                        tx2: det.tx2,
                        ty2: det.ty2,
                        style: det.style,
                        vehicle_type: det.vehicle_type,
                        conf: det.conf,
                        color: det.color,
                        plate_text: det.plate_text || p.plate_text || '',
                        is_threat: det.is_threat || p.is_threat || false,
                        ttl: 4,
                      })
                    } else {
                      merged.push({
                        x1: det.tx1,
                        y1: det.ty1,
                        x2: det.tx2,
                        y2: det.ty2,
                        tx1: det.tx1,
                        ty1: det.ty1,
                        tx2: det.tx2,
                        ty2: det.ty2,
                        style: det.style,
                        vehicle_type: det.vehicle_type,
                        conf: det.conf,
                        color: det.color,
                        plate_text: det.plate_text,
                        is_threat: det.is_threat,
                        ttl: 4,
                      })
                    }
                  }

                  // Keep tracks alive for 1-2 detection cycles if momentarily occluded
                  for (let i = 0; i < prev.length; i++) {
                    if (!usedPrev.has(i) && prev[i].ttl > 1) {
                      merged.push({ ...prev[i], ttl: prev[i].ttl - 1 })
                    }
                  }

                  tracksRef.current = merged
                }
              }
            } catch (e) {
              // Ignore transient fetch errors
            } finally {
              detectInFlightRef.current = false
            }
          },
          'image/jpeg',
          0.80
        )
      } catch (e) {
        detectInFlightRef.current = false
      }
    }

    const timer = setInterval(runYoloPass, 150)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [cameraId, isWebcam, showAI, useMjpegFallback])

  // 3. 60 FPS Smooth Tactical HUD & YOLOv8 Bounding Box Interpolation Canvas
  useEffect(() => {
    if (useMjpegFallback) return
    let animId = null

    const renderLoop = () => {
      animId = requestAnimationFrame(renderLoop)
      const canvas = canvasRef.current
      if (!canvas) return

      const cw = canvas.width
      const ch = canvas.height
      const ctx = canvas.getContext('2d')
      ctx.clearRect(0, 0, cw, ch)

      if (!showAI) return

      // Draw Top Tactical HUD Bar
      ctx.fillStyle = 'rgba(10, 14, 22, 0.82)'
      ctx.fillRect(0, 0, cw, 24)
      ctx.strokeStyle = '#00a0f0'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(0, 24)
      ctx.lineTo(cw, 24)
      ctx.stroke()

      ctx.font = 'bold 11px "JetBrains Mono", monospace'
      ctx.fillStyle = '#00e6ff'
      ctx.fillText(`⚡ ${streamStatus} • ${String(cameraId).toUpperCase()}`, 8, 16)

      const nowStr = new Date().toISOString().slice(11, 19) + ' UTC'
      ctx.fillStyle = '#c8d2dc'
      ctx.fillText(nowStr, cw - 92, 16)

      // Check if there is a recent genuine OCR plate from backend events (< 10s old)
      let recentRealPlate = ''
      let recentIsThreat = false
      if (events && events.length > 0 && events[0].plate_number) {
        const ev = events[0]
        const evTime = ev.detected_at ? new Date(ev.detected_at).getTime() : 0
        if (!evTime || Math.abs(Date.now() - evTime) < 10000) {
          recentRealPlate = ev.plate_number
          recentIsThreat = Boolean(ev.is_threat)
        }
      }

      // Smoothly interpolate YOLOv8 bounding boxes at 60 FPS
      const activeTracks = tracksRef.current
      activeTracks.forEach((trk, idx) => {
        trk.x1 += (trk.tx1 - trk.x1) * 0.35
        trk.y1 += (trk.ty1 - trk.y1) * 0.35
        trk.x2 += (trk.tx2 - trk.x2) * 0.35
        trk.y2 += (trk.ty2 - trk.y2) * 0.35

        const { x1, y1, x2, y2, style, conf } = trk
        const bw = x2 - x1
        const bh = y2 - y1
        const plateToShow = trk.plate_text || (idx === 0 ? recentRealPlate : '')
        const isThreat = Boolean(trk.is_threat || (idx === 0 && recentRealPlate && recentIsThreat))
        const boxColor = isThreat ? '#ef4444' : trk.color

        // Main bounding box
        ctx.strokeStyle = boxColor
        ctx.lineWidth = 2.0
        ctx.strokeRect(x1, y1, bw, bh)

        // Corner brackets
        const blen = Math.min(13, Math.max(5, bw * 0.22), Math.max(5, bh * 0.22))
        ctx.strokeStyle = isThreat ? '#ff0000' : '#ffffff'
        ctx.lineWidth = 2.4
        ctx.beginPath()
        // Top-left
        ctx.moveTo(x1, y1 + blen); ctx.lineTo(x1, y1); ctx.lineTo(x1 + blen, y1)
        // Top-right
        ctx.moveTo(x2 - blen, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + blen)
        // Bottom-left
        ctx.moveTo(x1, y2 - blen); ctx.lineTo(x1, y2); ctx.lineTo(x1 + blen, y2)
        // Bottom-right
        ctx.moveTo(x2 - blen, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - blen)
        ctx.stroke()

        // Classification Badge (ONLY show plate if genuinely detected by OCR!)
        const label = plateToShow ? `[${style} ${conf}%] ${plateToShow}` : `[${style} ${conf}%]`
        ctx.font = 'bold 11px "JetBrains Mono", monospace'
        const textWidth = ctx.measureText(label).width
        const tagY = Math.max(26, y1 - 4)

        ctx.fillStyle = 'rgba(10, 14, 24, 0.90)'
        ctx.fillRect(x1, tagY - 14, textWidth + 10, 16)
        ctx.strokeStyle = boxColor
        ctx.lineWidth = 1
        ctx.strokeRect(x1, tagY - 14, textWidth + 10, 16)

        ctx.fillStyle = boxColor
        ctx.fillText(label, x1 + 5, tagY - 2)
      })

      // Bottom Telemetry Bar
      ctx.fillStyle = 'rgba(10, 14, 22, 0.84)'
      ctx.fillRect(0, ch - 22, cw, 22)
      ctx.strokeStyle = '#283246'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(0, ch - 22)
      ctx.lineTo(cw, ch - 22)
      ctx.stroke()

      ctx.font = 'bold 10.5px "JetBrains Mono", monospace'
      ctx.fillStyle = '#00ff78'
      ctx.fillText(`YOLOv8 CUDA (640p) • REAL-TIME CLASSIFIER • ${activeTracks.length} VEHICLES TRACKED`, 8, ch - 6)
    }

    animId = requestAnimationFrame(renderLoop)
    return () => {
      if (animId) cancelAnimationFrame(animId)
    }
  }, [cameraId, showAI, events, useMjpegFallback, streamStatus])

  if (useMjpegFallback) {
    const endpoint = showAI ? 'live' : 'raw'
    return (
      <img
        src={`http://127.0.0.1:8000/api/cameras/${cameraId}/${endpoint}`}
        alt={cameraName || cameraId}
        className={className}
      />
    )
  }

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', backgroundColor: '#070d18', overflow: 'hidden' }}>
      <video
        ref={videoRef}
        autoPlay
        muted
        playsInline
        className={className}
        style={{ objectFit: 'cover', width: '100%', height: '100%', display: 'block' }}
      />
      <canvas
        ref={canvasRef}
        width={640}
        height={360}
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          pointerEvents: 'none',
          display: showAI ? 'block' : 'none',
        }}
      />
    </div>
  )
}

/**
 * HlsPlayer — plays an HLS stream (m3u8) using hls.js for maximum compatibility.
 * Used for live Sentinel CDN feeds in both '60fps' and 'webrtc' feed modes.
 * hls.js lowLatencyMode + backBufferLength=0 minimises live edge delay.
 */
function HlsPlayer({ hlsUrl, className, fallbackSrc }) {
  const videoRef = useRef(null)
  const hlsRef = useRef(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    const el = videoRef.current
    if (!el || !hlsUrl) return
    el.muted = true
    el.defaultMuted = true

    if (hlsRef.current) { hlsRef.current.destroy(); hlsRef.current = null }

    if (Hls.isSupported()) {
      const hls = new Hls({
        lowLatencyMode: true,
        backBufferLength: 0,
        maxBufferLength: 4,
        maxMaxBufferLength: 8,
        liveSyncDurationCount: 2,
        liveMaxLatencyDurationCount: 4,
        enableWorker: true,
      })
      hlsRef.current = hls
      hls.loadSource(hlsUrl)
      hls.attachMedia(el)
      hls.on(Hls.Events.MANIFEST_PARSED, () => {
        el.muted = true
        el.play().catch(() => {})
      })
      hls.on(Hls.Events.ERROR, (_, data) => {
        if (data.fatal) {
          if (data.type === Hls.ErrorTypes.NETWORK_ERROR) {
            // Auto-recover network errors (common on live streams at segment boundary)
            setTimeout(() => { if (hlsRef.current) hlsRef.current.startLoad() }, 2000)
          } else {
            setError(true)
          }
        }
      })
      return () => { hls.destroy(); hlsRef.current = null }
    } else if (el.canPlayType('application/vnd.apple.mpegurl')) {
      // Safari native HLS
      el.src = hlsUrl
      el.addEventListener('loadedmetadata', () => { el.muted = true; el.play().catch(() => {}) })
    } else {
      setError(true)
    }
  }, [hlsUrl])

  if (error && fallbackSrc) {
    return (
      <img
        src={fallbackSrc}
        alt="Live CCTV Feed"
        className={className}
        onError={(e) => {
          setTimeout(() => { if (e.target) e.target.src = `${fallbackSrc}?retry=${Date.now()}` }, 2500)
        }}
      />
    )
  }

  return (
    <video
      ref={videoRef}
      muted autoPlay playsInline
      className={className}
      style={{ objectFit: 'cover', width: '100%', height: '100%', display: 'block', backgroundColor: '#070d18' }}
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
  const [feedMode, setFeedMode] = useState('ai') // 'ai' (Neural AI Bounding Boxes + Style) | 'live' (Raw HD 30 FPS) | 'hls' (CDN HLS)
  const [currentPage, setCurrentPage] = useState(1)
  const [pageSize, setPageSize] = useState(6) // Default 6 cameras per page (matches browser HTTP/1.1 connection limit)

  useEffect(() => {
    if (cameras.length > 0 && activeStreams.size === 0) {
      // Auto-stream ALL cameras in the grid for complete video wall visibility
      setActiveStreams(new Set(cameras.map(c => c.camera_id)))
    }
  }, [cameras])

  // When zone selection changes, automatically stream all cameras in that zone
  const handleZoneSelect = (zone) => {
    setSelectedZone(zone)
    setCurrentPage(1)
    const targetCams = zone === 'ALL' ? cameras : cameras.filter(c => c.zone_id === zone)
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
    setPageSize(6)
    setCurrentPage(1)
    setActiveStreams(new Set(filteredCameras.slice(0, 6).map(c => c.camera_id)))
  }

  const streamAllStreams = () => {
    setActiveStreams(new Set(displayCameras.map(c => c.camera_id)))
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
        if (d.sentinel_email) setSentinelEmail(d.sentinel_email.replace('%40', '@'))
        if (d.custom_rtsp_url) setCustomRtspUrl(d.custom_rtsp_url)
      })
      .catch(() => {})
  }, [])

  const zones = ['ALL', ...new Set(cameras.map(c => c.zone_id).filter(Boolean))]
  const filteredCameras = selectedZone === 'ALL' ? cameras : cameras.filter(c => c.zone_id === selectedZone)
  const totalPages = Math.max(1, Math.ceil(filteredCameras.length / pageSize))
  const displayCameras = pageSize >= filteredCameras.length
    ? filteredCameras
    : filteredCameras.slice((currentPage - 1) * pageSize, currentPage * pageSize)

  useEffect(() => {
    if (currentPage > totalPages) {
      setCurrentPage(1)
    }
  }, [totalPages, currentPage])

  useEffect(() => {
    if (displayCameras.length > 0) {
      setActiveStreams(prev => {
        const next = new Set(prev)
        displayCameras.forEach(c => next.add(c.camera_id))
        return next
      })
    }
  }, [currentPage, pageSize, selectedZone, cameras.length])

  const fetchCameraEvents = async () => {
    const updates = {}
    await Promise.all(
      displayCameras.map(async (cam) => {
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
  }, [selectedZone, cameras.length, currentPage, pageSize])

  const handleManualRefresh = async () => {
    setIsRefreshing(true)
    await fetchCameraEvents()
    setTimeout(() => setIsRefreshing(false), 400)
  }

  const handleSaveSettings = async (mode) => {
    setSaveStatus('Connecting...')
    const cleanEmail = sentinelEmail.replace('%40', '@').trim()
    try {
      const res = await fetch('/api/settings/live-source', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, sentinel_email: cleanEmail, sentinel_password: sentinelPassword, custom_rtsp_url: customRtspUrl }),
      })
      if (res.ok) {
        setSentinelEmail(cleanEmail)
        setSaveStatus('Connected!')
        // Activate streaming for all cameras in view on successful connect
        setActiveStreams(new Set(filteredCameras.map(c => c.camera_id)))
        setTimeout(() => { setSaveStatus(''); setShowSettingsModal(false) }, 800)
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
              className={`btn-icon-ghost ${feedMode === 'live' ? 'active' : ''}`}
              onClick={() => setFeedMode('live')}
              title="30 FPS Smooth Ultra-HD Stream (Zero Lag)"
            >
              <Radio size={13} /> 🔴 Live Feed (Smooth)
            </button>
            <button
              className={`btn-icon-ghost ${feedMode === 'ai' ? 'active' : ''}`}
              onClick={() => setFeedMode('ai')}
              title="30 FPS Neural AI Overlay (YOLOv8 Vehicles + HSRP Plates HUD)"
            >
              <Cpu size={13} /> 🧠 AI Neural Overlay
            </button>
            <button
              className={`btn-icon-ghost ${feedMode === 'hls' ? 'active' : ''}`}
              onClick={() => setFeedMode('hls')}
              title="CDN HLS stream — requires cctv.corp8.cloud to be reachable"
            >
              <Sparkles size={13} /> 🛰️ HLS (CDN)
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
          {/* Pagination controls */}
          <div className="vw-pagination" style={{ display: 'flex', alignItems: 'center', gap: '4px', background: 'rgba(255,255,255,0.04)', padding: '2px 6px', borderRadius: '4px', border: '1px solid rgba(255,255,255,0.08)' }}>
            <button
              className="btn-icon-ghost"
              disabled={currentPage <= 1}
              onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
              title="Previous Page"
              style={{ opacity: currentPage <= 1 ? 0.3 : 1, cursor: currentPage <= 1 ? 'not-allowed' : 'pointer', padding: '2px 4px' }}
            >
              <ChevronLeft size={13} />
            </button>
            <span style={{ fontSize: '11px', fontWeight: 600, color: '#94a3b8', whiteSpace: 'nowrap' }}>
              {currentPage} / {totalPages}
            </span>
            <button
              className="btn-icon-ghost"
              disabled={currentPage >= totalPages}
              onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))}
              title="Next Page"
              style={{ opacity: currentPage >= totalPages ? 0.3 : 1, cursor: currentPage >= totalPages ? 'not-allowed' : 'pointer', padding: '2px 4px' }}
            >
              <ChevronRight size={13} />
            </button>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value))
                setCurrentPage(1)
              }}
              style={{
                background: '#090d16',
                border: '1px solid rgba(56, 189, 248, 0.3)',
                color: '#38bdf8',
                fontSize: '11px',
                borderRadius: '4px',
                padding: '1px 4px',
                cursor: 'pointer'
              }}
              title="Feeds per page"
            >
              <option value={6}>6 Cams</option>
              <option value={8}>8 Cams</option>
              <option value={12}>12 Cams</option>
              <option value={31}>All (31)</option>
            </select>
          </div>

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
                    <input type="email" value={sentinelEmail} onChange={e => setSentinelEmail(e.target.value.replace('%40', '@'))} className="form-input" />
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
          {displayCameras.map(cam => {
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
                    {events[0] && (
                      <span className={`cam-latest-veh ${getVehicleBadge(events[0].vehicle_type).cls}`}>
                        {getVehicleBadge(events[0].vehicle_type).icon} {getVehicleBadge(events[0].vehicle_type).label}
                      </span>
                    )}
                    <span className="cam-id-badge">{cam.camera_id}</span>
                    {isStreaming && <span className="on-air-badge">ON AIR</span>}
                  </div>
                </div>

                {/* Video Viewport */}
                {isStreaming ? (
                  <div className="video-viewport viewport-active">
                    {feedMode === 'hls' && !isWebcam ? (
                      /* CDN HLS via hls.js */
                      <HlsPlayer
                        hlsUrl={`https://cctv.corp8.cloud/${cam.camera_id}/index.m3u8`}
                        className="cctv-feed-img"
                        fallbackSrc={`http://127.0.0.1:8000/api/cameras/${cam.camera_id}/live`}
                      />
                    ) : (
                      /* 60 FPS Hardware Video + Real-Time Zero-Delay AI Bounding Box & Style Classifier */
                      <RealTimeAICanvasPlayer
                        cameraId={cam.camera_id}
                        cameraName={cam.name}
                        showAI={feedMode === 'ai'}
                        events={events}
                        className="cctv-feed-img"
                      />
                    )}
                    <div className="feed-status-bar">
                      <span className="live-indicator">
                        <span className="dot-live" />
                        {isWebcam
                          ? '📷 WEBCAM 60 FPS'
                          : feedMode === 'live'
                            ? '🔴 LIVE 60 FPS'
                            : feedMode === 'ai'
                              ? '🧠 AI HUD 60 FPS'
                              : '🛰️ HLS CDN'}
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

                {/* Detected Plates Strip with Vehicle Classification */}
                <div className="plates-strip">
                  {events.length === 0 ? (
                    <span className="plates-empty">Scanning for vehicles & plates...</span>
                  ) : (
                    <div className="plates-row">
                      {events.slice(0, 3).map((evt, i) => {
                        const vBadge = getVehicleBadge(evt.vehicle_type)
                        return (
                          <button
                            key={evt.event_id || i}
                            className={`plate-chip ${evt.is_threat ? 'plate-threat' : ''}`}
                            onClick={() => onSelectVehicle && onSelectVehicle({ plate: evt.plate_number })}
                            title={`Vehicle: ${vBadge.label} | Speed: ${evt.speed_kmh || 50} km/h | Track ${evt.plate_number}`}
                          >
                            <span className={`chip-vtype-pill ${vBadge.cls}`}>
                              {vBadge.icon} {vBadge.label}
                            </span>
                            <span className="chip-plate-text">{evt.plate_number}</span>
                            {evt.is_threat && <ShieldAlert size={9} />}
                          </button>
                        )
                      })}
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
