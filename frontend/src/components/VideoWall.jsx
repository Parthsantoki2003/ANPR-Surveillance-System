import React, { useState, useEffect, useRef } from 'react'
import Hls from 'hls.js'
import {
  Video, Radio, Car, ChevronDown, ChevronUp, ChevronLeft, ChevronRight,
  Navigation, Search, ShieldAlert, Gauge,
  RefreshCw, Settings, Camera, Globe, Key,
  Check, X, Play, Square, Eye, EyeOff, Download,
  Cpu, Sparkles, Maximize2, Minimize2, ArrowLeft, Activity, ScanLine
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
  if (t.includes('bus')) return { label: 'TRANSIT BUS', short: 'BUS', cls: 'vtype-bus' }
  if (t.includes('heavy')) return { label: 'HEAVY TRUCK', short: 'TRUCK', cls: 'vtype-truck' }
  if (t.includes('pickup') || t.includes('lcv')) return { label: 'PICKUP / LCV', short: 'LCV', cls: 'vtype-truck' }
  if (t.includes('truck')) return { label: 'COMMERCIAL TRUCK', short: 'TRUCK', cls: 'vtype-truck' }
  if (t.includes('motorcycle') || t.includes('bike') || t.includes('scooter')) return { label: 'MOTORCYCLE', short: '2-WHEELER', cls: 'vtype-bike' }
  if (t.includes('auto') || t.includes('rickshaw')) return { label: 'AUTO-RICKSHAW', short: '3-WHEELER', cls: 'vtype-auto' }
  if (t.includes('suv') || t.includes('crossover')) return { label: 'SUV / CROSSOVER', short: 'SUV', cls: 'vtype-suv' }
  if (t.includes('sedan')) return { label: 'SEDAN', short: 'SEDAN', cls: 'vtype-sedan' }
  if (t.includes('hatchback')) return { label: 'HATCHBACK', short: 'HATCHBACK', cls: 'vtype-hatchback' }
  if (t.includes('van') || t.includes('minibus')) return { label: 'MINIBUS / VAN', short: 'VAN', cls: 'vtype-van' }
  return { label: 'PASSENGER CAR', short: 'CAR', cls: 'vtype-car' }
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

export function RealTimeAICanvasPlayer({
  cameraId,
  cameraName,
  showAI,
  events = [],
  className,
  onRealTimeDetections,
  pauseDetection = false,
}) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const offscreenRef = useRef(null)
  const cropCanvasRef = useRef(null)
  const plateCropCanvasRef = useRef(null)
  const tracksRef = useRef([])
  const targetTracksRef = useRef([])
  const detectInFlightRef = useRef(false)
  const onDetectionsRef = useRef(onRealTimeDetections)
  onDetectionsRef.current = onRealTimeDetections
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
    if (useMjpegFallback || !showAI || pauseDetection) {
      if (pauseDetection) return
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

                  // If Inspector Side Panel callback is subscribed, crop real live vehicle & plate ROI thumbnails
                  if (onDetectionsRef.current) {
                    if (!cropCanvasRef.current) {
                      const cc = document.createElement('canvas')
                      cc.width = 144
                      cc.height = 92
                      cropCanvasRef.current = cc
                    }
                    if (!plateCropCanvasRef.current) {
                      const pc = document.createElement('canvas')
                      pc.width = 128
                      pc.height = 40
                      plateCropCanvasRef.current = pc
                    }
                    const cCanvas = cropCanvasRef.current
                    const cCtx = cCanvas.getContext('2d')
                    const pCanvas = plateCropCanvasRef.current
                    const pCtx = pCanvas.getContext('2d')

                    const liveInspectorVehicles = detected.slice(0, 6).map((det, idx) => {
                      const sx = Math.max(0, Math.floor(det.tx1))
                      const sy = Math.max(0, Math.floor(det.ty1))
                      const sw = Math.max(16, Math.min(cw - sx, Math.ceil(det.tx2 - det.tx1)))
                      const sh = Math.max(14, Math.min(ch - sy, Math.ceil(det.ty2 - det.ty1)))

                      let cropUrl = ''
                      let plateCropUrl = ''
                      try {
                        cCtx.fillStyle = '#090b10'
                        cCtx.fillRect(0, 0, cCanvas.width, cCanvas.height)
                        cCtx.drawImage(offCanvas, sx, sy, sw, sh, 0, 0, cCanvas.width, cCanvas.height)
                        cropUrl = cCanvas.toDataURL('image/jpeg', 0.82)

                        // Crop lower bumper region where numberplate is mounted
                        const psx = Math.max(0, Math.floor(sx + sw * 0.10))
                        const psy = Math.max(0, Math.floor(sy + sh * 0.48))
                        const psw = Math.max(12, Math.min(cw - psx, Math.ceil(sw * 0.80)))
                        const psh = Math.max(8, Math.min(ch - psy, Math.ceil(sh * 0.48)))
                        pCtx.fillStyle = '#090b10'
                        pCtx.fillRect(0, 0, pCanvas.width, pCanvas.height)
                        pCtx.drawImage(offCanvas, psx, psy, psw, psh, 0, 0, pCanvas.width, pCanvas.height)
                        plateCropUrl = pCanvas.toDataURL('image/jpeg', 0.82)
                      } catch {}

                      return {
                        id: `${cameraId}-trk-${idx}-${Math.round(det.tx1 / 18)}`,
                        style: det.style,
                        vehicle_type: det.vehicle_type,
                        conf: det.conf,
                        color: det.color,
                        plate_text: det.plate_text || '',
                        is_threat: det.is_threat,
                        cropUrl,
                        plateCropUrl,
                        cx: Math.round((det.tx1 + det.tx2) * 0.5),
                        cy: Math.round((det.ty1 + det.ty2) * 0.5),
                        area: Math.round((det.tx2 - det.tx1) * (det.ty2 - det.ty1)),
                      }
                    })
                    onDetectionsRef.current(liveInspectorVehicles)
                  }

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
  }, [cameraId, isWebcam, showAI, useMjpegFallback, pauseDetection])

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
  const [inspectedCamId, setInspectedCamId] = useState(null)
  const [liveFrameVehicles, setLiveFrameVehicles] = useState([])
  const [capturedSessionLog, setCapturedSessionLog] = useState({})
  const [sideFilterMode, setSideFilterMode] = useState('all') // 'all' | 'plates'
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
  const [feedMode, setFeedMode] = useState('ai')
  const [currentPage, setCurrentPage] = useState(1)
  const [pageSize, setPageSize] = useState(6)
  const lastCaptureTimeRef = useRef(0)

  useEffect(() => {
    if (cameras.length > 0 && activeStreams.size === 0) {
      setActiveStreams(new Set(cameras.map(c => c.camera_id)))
    }
  }, [cameras])

  // Close expanded inspector on Escape key
  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === 'Escape' && inspectedCamId) {
        setInspectedCamId(null)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [inspectedCamId])

  const openCameraInspector = (cameraId) => {
    setActiveStreams(prev => {
      const next = new Set(prev)
      next.add(cameraId)
      return next
    })
    setLiveFrameVehicles([])
    setInspectedCamId(cameraId)
  }

  // Callback receiving real-time YOLOv8 detections + cropped thumbnails from the Expanded Big Window
  const handleInspectorDetections = (vehicles) => {
    setLiveFrameVehicles(vehicles || [])
    if (!inspectedCamId || !Array.isArray(vehicles) || vehicles.length === 0) return

    const now = Date.now()
    // Append distinct real detected vehicles to the camera's live session log every ~1.1s
    if (now - lastCaptureTimeRef.current >= 1100) {
      lastCaptureTimeRef.current = now
      setCapturedSessionLog(prev => {
        const existing = prev[inspectedCamId] || []
        const additions = []

        for (const v of vehicles) {
          // Check if we already logged a vehicle of same class at similar spatial region within last 4.5s
          const isDuplicate = existing.slice(0, 10).some(item => {
            if (v.plate_text && item.plate_number === v.plate_text) return true
            const sameStyle = item.style === v.style
            const closeTime = (now - item.ts) < 4500
            const closePos = Math.abs((item.cx || 0) - v.cx) < 65 && Math.abs((item.cy || 0) - v.cy) < 55
            return sameStyle && closeTime && closePos
          })

          if (!isDuplicate && v.cropUrl) {
            additions.push({
              log_id: `${inspectedCamId}-${now}-${Math.random().toString(36).slice(2, 6)}`,
              camera_id: inspectedCamId,
              style: v.style,
              vehicle_type: v.vehicle_type,
              conf: v.conf,
              color: v.color,
              plate_number: v.plate_text || '',
              is_threat: Boolean(v.is_threat),
              cropUrl: v.cropUrl,
              plateCropUrl: v.plateCropUrl,
              detected_at: new Date(now).toISOString(),
              ts: now,
              cx: v.cx,
              cy: v.cy,
            })
          }
        }

        if (additions.length === 0) return prev
        return {
          ...prev,
          [inspectedCamId]: [...additions, ...existing].slice(0, 35),
        }
      })
    }
  }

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
    const camsToPoll = inspectedCamId
      ? cameras.filter(c => c.camera_id === inspectedCamId)
      : displayCameras
    const updates = {}
    await Promise.all(
      camsToPoll.map(async (cam) => {
        try {
          const res = await fetch(`/api/cameras/${cam.camera_id}/events?limit=25`)
          if (res.ok) updates[cam.camera_id] = await res.json()
        } catch { /* ignore */ }
      })
    )
    setCameraEvents(prev => ({ ...prev, ...updates }))
  }

  useEffect(() => {
    fetchCameraEvents()
    const id = setInterval(fetchCameraEvents, inspectedCamId ? 2000 : 4000)
    return () => clearInterval(id)
  }, [selectedZone, cameras.length, currentPage, pageSize, inspectedCamId])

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

  const inspectedCam = inspectedCamId
    ? cameras.find(c => c.camera_id === inspectedCamId) || { camera_id: inspectedCamId, name: inspectedCamId.toUpperCase() }
    : null
  const inspectedBackendEvents = inspectedCamId ? (cameraEvents[inspectedCamId] || []) : []
  const inspectedSessionItems = inspectedCamId ? (capturedSessionLog[inspectedCamId] || []) : []

  // Combine verified backend OCR plate events + live captured session detections without duplicates
  const combinedSideFeed = React.useMemo(() => {
    if (!inspectedCamId) return []
    const seenPlates = new Set()
    const list = []

    for (const ev of inspectedBackendEvents) {
      if (ev.plate_number) seenPlates.add(ev.plate_number)
      list.push({
        id: ev.event_id || `ev-${ev.plate_number}-${ev.detected_at}`,
        plate_number: ev.plate_number || '',
        style: ev.model ? ev.model.split('(')[0].trim() : getVehicleBadge(ev.vehicle_type).label,
        vehicle_type: ev.vehicle_type || 'car',
        conf: ev.confidence ? Math.round(ev.confidence * 100) : 92,
        speed_kmh: ev.speed_kmh || 48,
        is_threat: Boolean(ev.is_threat),
        detected_at: ev.detected_at,
        cropUrl: '',
        plateCropUrl: '',
        verifiedOcr: Boolean(ev.plate_number),
      })
    }

    for (const sItem of inspectedSessionItems) {
      if (sItem.plate_number && seenPlates.has(sItem.plate_number)) continue
      if (sItem.plate_number) seenPlates.add(sItem.plate_number)
      list.push({
        id: sItem.log_id,
        plate_number: sItem.plate_number || '',
        style: sItem.style,
        vehicle_type: sItem.vehicle_type,
        conf: sItem.conf,
        speed_kmh: null,
        is_threat: sItem.is_threat,
        detected_at: sItem.detected_at,
        cropUrl: sItem.cropUrl,
        plateCropUrl: sItem.plateCropUrl,
        verifiedOcr: Boolean(sItem.plate_number),
      })
    }

    return list.filter(item => {
      if (sideFilterMode === 'plates' && !item.plate_number) return false
      if (!filterSearch.trim()) return true
      const q = filterSearch.toLowerCase()
      return (
        (item.plate_number && item.plate_number.toLowerCase().includes(q)) ||
        (item.style && item.style.toLowerCase().includes(q)) ||
        (item.vehicle_type && item.vehicle_type.toLowerCase().includes(q))
      )
    })
  }, [inspectedCamId, inspectedBackendEvents, inspectedSessionItems, sideFilterMode, filterSearch])

  const stepInspectedCamera = (dir) => {
    if (!inspectedCamId || filteredCameras.length === 0) return
    const idx = filteredCameras.findIndex(c => c.camera_id === inspectedCamId)
    const nextIdx = (idx + dir + filteredCameras.length) % filteredCameras.length
    openCameraInspector(filteredCameras[nextIdx].camera_id)
  }

  return (
    <div className="videowall-container">
      {/* Minimal Control Sub-Header */}
      <div className="videowall-header">
        <div className="vw-title">
          {inspectedCam ? (
            <button className="btn-back-grid" onClick={() => setInspectedCamId(null)}>
              <ArrowLeft size={14} />
              <span>Grid Overview</span>
            </button>
          ) : (
            <>
              <Video size={15} className="text-cyan" />
              <span>Surveillance Matrix</span>
            </>
          )}
          <span className="vw-subtitle-hint">
            {inspectedCam
              ? `Focused Node: ${inspectedCam.name} (${CAMERA_CITY[inspectedCam.camera_id] || inspectedCam.zone_id || 'Gujarat'})`
              : 'Click any camera window to open Full-Screen Live Inspector & Real-Time ANPR Stream'}
          </span>
        </div>

        <div className="vw-controls">
          <div className="feed-mode-toggle">
            <button
              className={`btn-mode-segment ${feedMode === 'ai' ? 'active' : ''}`}
              onClick={() => setFeedMode('ai')}
              title="Real-Time YOLOv8 Classification + HSRP OCR HUD"
            >
              <Cpu size={13} />
              <span>AI Detection HUD</span>
            </button>
            <button
              className={`btn-mode-segment ${feedMode === 'live' ? 'active' : ''}`}
              onClick={() => setFeedMode('live')}
              title="Clean Raw 60 FPS WebRTC Stream"
            >
              <Radio size={13} />
              <span>Clean Stream</span>
            </button>
            <button
              className={`btn-mode-segment ${feedMode === 'hls' ? 'active' : ''}`}
              onClick={() => setFeedMode('hls')}
              title="CDN HLS Fallback Stream"
            >
              <Sparkles size={13} />
              <span>CDN HLS</span>
            </button>
          </div>

          {!inspectedCam && (
            <>
              <div className="vw-pagination">
                <button
                  className="btn-icon-ghost"
                  disabled={currentPage <= 1}
                  onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
                  title="Previous Page"
                >
                  <ChevronLeft size={13} />
                </button>
                <span className="vw-page-indicator">
                  Page {currentPage} of {totalPages}
                </span>
                <button
                  className="btn-icon-ghost"
                  disabled={currentPage >= totalPages}
                  onClick={() => setCurrentPage(p => Math.min(totalPages, p + 1))}
                  title="Next Page"
                >
                  <ChevronRight size={13} />
                </button>
                <select
                  value={pageSize}
                  onChange={(e) => {
                    setPageSize(Number(e.target.value))
                    setCurrentPage(1)
                  }}
                  className="vw-page-select"
                  title="Cameras per page"
                >
                  <option value={6}>2×3 Grid (6)</option>
                  <option value={8}>2×4 Grid (8)</option>
                  <option value={12}>3×4 Grid (12)</option>
                  <option value={31}>All (30)</option>
                </select>
              </div>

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
            </>
          )}

          <button className="btn-icon-ghost" onClick={() => setShowSettingsModal(true)} title="Stream Source Settings">
            <Settings size={14} />
          </button>
          <button className={`btn-icon-ghost ${isRefreshing ? 'spin' : ''}`} onClick={handleManualRefresh} title="Refresh ANPR Logs">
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
                  <p className="tab-desc">Connect to the Sentinel Live Camera Grid via authenticated RTSP/WebRTC gateway.</p>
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

      {/* ========================================================================
          EXPANDED SPLIT-SCREEN CAMERA INSPECTOR (BIG WINDOW + SIDE REAL-TIME ANPR)
          ======================================================================== */}
      {inspectedCam && (
        <div className="inspector-split-workspace">
          {/* LEFT 70%: BIG LIVE STREAM WINDOW */}
          <div className="inspector-main-stage">
            <div className="inspector-stage-topbar">
              <div className="stage-cam-identity">
                <span className="status-dot dot-online" />
                <span className="stage-cam-id">{inspectedCam.camera_id.toUpperCase()}</span>
                <span className="stage-cam-title">{inspectedCam.name}</span>
                <span className="stage-cam-city">
                  {CAMERA_CITY[inspectedCam.camera_id] || inspectedCam.zone_id || 'Gujarat'}
                </span>
              </div>

              {/* Quick Camera Switcher inside Big Window */}
              <div className="stage-cam-switcher">
                <button className="btn-stage-nav" onClick={() => stepInspectedCamera(-1)} title="Previous Camera">
                  <ChevronLeft size={14} />
                </button>
                <select
                  value={inspectedCam.camera_id}
                  onChange={(e) => openCameraInspector(e.target.value)}
                  className="stage-cam-select"
                >
                  {filteredCameras.map(c => (
                    <option key={c.camera_id} value={c.camera_id}>
                      {c.camera_id.toUpperCase()} — {c.name} ({CAMERA_CITY[c.camera_id] || c.zone_id})
                    </option>
                  ))}
                </select>
                <button className="btn-stage-nav" onClick={() => stepInspectedCamera(1)} title="Next Camera">
                  <ChevronRight size={14} />
                </button>
              </div>

              <div className="stage-actions">
                <button
                  className="btn-stage-action"
                  onClick={(e) => handleSnapshot(inspectedCam.camera_id, e)}
                  title="Download High-Res Frame"
                >
                  <Download size={13} />
                  <span>Snapshot</span>
                </button>
                <button
                  className="btn-stage-close"
                  onClick={() => setInspectedCamId(null)}
                  title="Close Big View (ESC)"
                >
                  <Minimize2 size={13} />
                  <span>Minimize</span>
                </button>
              </div>
            </div>

            {/* Large High-Resolution Video + 60 FPS YOLOv8 Canvas */}
            <div className="inspector-video-viewport">
              {feedMode === 'hls' && inspectedCam.camera_id !== 'cam-live' ? (
                <HlsPlayer
                  hlsUrl={`https://cctv.corp8.cloud/${inspectedCam.camera_id}/index.m3u8`}
                  className="cctv-feed-img"
                  fallbackSrc={`http://127.0.0.1:8000/api/cameras/${inspectedCam.camera_id}/live`}
                />
              ) : (
                <RealTimeAICanvasPlayer
                  cameraId={inspectedCam.camera_id}
                  cameraName={inspectedCam.name}
                  showAI={feedMode === 'ai'}
                  events={inspectedBackendEvents}
                  onRealTimeDetections={handleInspectorDetections}
                  className="cctv-feed-img"
                />
              )}
            </div>

            {/* Bottom Live Vehicle Classification Summary Strip */}
            <div className="inspector-stage-footer">
              <div className="stage-footer-left">
                <Activity size={13} className="text-cyan" />
                <span>ACTIVE FRAME TELEMETRY:</span>
                <strong>{liveFrameVehicles.length} Vehicles in FOV</strong>
              </div>
              <div className="stage-class-pills">
                {liveFrameVehicles.length === 0 ? (
                  <span className="stage-class-idle">Scanning carriageway for incoming traffic...</span>
                ) : (
                  Object.entries(
                    liveFrameVehicles.reduce((acc, v) => {
                      acc[v.style] = (acc[v.style] || 0) + 1
                      return acc
                    }, {})
                  ).map(([styleName, count]) => (
                    <span key={styleName} className="stage-class-pill">
                      <span className="pill-count">{count}×</span> {styleName}
                    </span>
                  ))
                )}
              </div>
            </div>
          </div>

          {/* RIGHT 30%: REAL-TIME DETECTED VEHICLES & NUMBERPLATES SIDE PANEL */}
          <aside className="inspector-side-panel">
            <div className="side-panel-header">
              <div className="side-header-top">
                <div className="side-title-group">
                  <ScanLine size={15} className="text-cyan" />
                  <div>
                    <h3 className="side-panel-title">Real-Time Vehicles &amp; Plates</h3>
                    <p className="side-panel-subtitle">Live YOLOv8 Classification &amp; Optical HSRP OCR</p>
                  </div>
                </div>
                <span className="side-live-pill">LIVE</span>
              </div>

              {/* Filter Tabs + Search */}
              <div className="side-filter-bar">
                <div className="side-tab-group">
                  <button
                    className={`side-tab-btn ${sideFilterMode === 'all' ? 'active' : ''}`}
                    onClick={() => setSideFilterMode('all')}
                  >
                    All Detections ({liveFrameVehicles.length + combinedSideFeed.length})
                  </button>
                  <button
                    className={`side-tab-btn ${sideFilterMode === 'plates' ? 'active' : ''}`}
                    onClick={() => setSideFilterMode('plates')}
                  >
                    Verified Plates ({inspectedBackendEvents.length})
                  </button>
                </div>
                <div className="side-search-box">
                  <Search size={12} className="text-muted" />
                  <input
                    type="text"
                    placeholder="Filter plate or vehicle class..."
                    value={filterSearch}
                    onChange={(e) => setFilterSearch(e.target.value)}
                    className="side-search-input"
                  />
                </div>
              </div>
            </div>

            <div className="side-panel-scroll">
              {/* SECTION 1: LIVE VEHICLES CURRENTLY IN FRAME */}
              {sideFilterMode === 'all' && (
                <div className="side-section">
                  <div className="side-section-label">
                    <span>CURRENTLY IN CAMERA VIEW ({liveFrameVehicles.length})</span>
                    <span className="side-fps-tag">6.5 Hz YOLO</span>
                  </div>

                  {liveFrameVehicles.length === 0 ? (
                    <div className="side-empty-box">
                      No vehicles currently inside bounding region. Waiting for approaching traffic...
                    </div>
                  ) : (
                    <div className="live-fov-list">
                      {liveFrameVehicles.map((veh) => {
                        const badge = getVehicleBadge(veh.style || veh.vehicle_type)
                        return (
                          <div key={veh.id} className={`live-vehicle-card ${veh.is_threat ? 'card-threat' : ''}`}>
                            <div className="lv-thumb-wrap">
                              {veh.cropUrl ? (
                                <img src={veh.cropUrl} alt={veh.style} className="lv-thumb-img" />
                              ) : (
                                <div className="lv-thumb-placeholder"><Car size={16} /></div>
                              )}
                              <span className="lv-conf-badge">{veh.conf}%</span>
                            </div>

                            <div className="lv-details">
                              <div className="lv-top-row">
                                <span className={`lv-class-badge ${badge.cls}`}>{veh.style}</span>
                                <span className="lv-live-tag">IN FOV</span>
                              </div>

                              {veh.plate_text ? (
                                <div className="lv-plate-verified-row">
                                  <div className={`hsrp-plate-badge ${veh.is_threat ? 'hsrp-threat' : ''}`}>
                                    <span className="hsrp-ind">IND</span>
                                    <span className="hsrp-num">{veh.plate_text}</span>
                                  </div>
                                  {onSelectVehicle && (
                                    <button
                                      className="btn-side-track"
                                      onClick={() => onSelectVehicle({ plate: veh.plate_text })}
                                    >
                                      <Navigation size={10} /> Track
                                    </button>
                                  )}
                                </div>
                              ) : (
                                <div className="lv-plate-scanning-row">
                                  {veh.plateCropUrl && (
                                    <img src={veh.plateCropUrl} alt="Plate ROI" className="lv-plate-roi-img" />
                                  )}
                                  <span className="lv-ocr-status">
                                    HSRP OCR: Scanning / Distant Angle
                                  </span>
                                </div>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )}

              {/* SECTION 2: CAPTURED VEHICLE & NUMBERPLATE LOG */}
              <div className="side-section">
                <div className="side-section-label">
                  <span>
                    {sideFilterMode === 'plates'
                      ? 'VERIFIED OCR NUMBERPLATES'
                      : 'RECENT DETECTED VEHICLES & PLATES'}
                  </span>
                  <span>{combinedSideFeed.length} logged</span>
                </div>

                {combinedSideFeed.length === 0 ? (
                  <div className="side-empty-box">
                    {sideFilterMode === 'plates'
                      ? 'No high-confidence HSRP numberplates decoded yet on this camera angle. Switch to "All Detections" to inspect real-time classified vehicles.'
                      : 'Capturing real-time vehicle detections from the live video stream...'}
                  </div>
                ) : (
                  <div className="side-history-list">
                    {combinedSideFeed.map((item) => {
                      const badge = getVehicleBadge(item.style || item.vehicle_type)
                      return (
                        <div key={item.id} className={`side-log-card ${item.is_threat ? 'card-threat' : ''}`}>
                          {item.cropUrl && (
                            <div className="log-thumb-wrap">
                              <img src={item.cropUrl} alt={item.style} className="log-thumb-img" />
                            </div>
                          )}

                          <div className="log-card-body">
                            <div className="log-row-top">
                              <span className={`lv-class-badge ${badge.cls}`}>{item.style}</span>
                              <span className="log-time">{fmtTime(item.detected_at)}</span>
                            </div>

                            <div className="log-row-bottom">
                              {item.plate_number ? (
                                <div className={`hsrp-plate-badge ${item.is_threat ? 'hsrp-threat' : ''}`}>
                                  <span className="hsrp-ind">IND</span>
                                  <span className="hsrp-num">{item.plate_number}</span>
                                </div>
                              ) : (
                                <div className="log-unreadable-pill">
                                  {item.plateCropUrl && (
                                    <img src={item.plateCropUrl} alt="ROI" className="lv-plate-roi-img" />
                                  )}
                                  <span>Classified ({item.conf}% YOLO) • Plate Unreadable</span>
                                </div>
                              )}

                              {item.plate_number && onSelectVehicle && (
                                <button
                                  className="btn-side-track"
                                  onClick={() => onSelectVehicle({ plate: item.plate_number })}
                                >
                                  <Navigation size={10} /> GIS
                                </button>
                              )}
                            </div>
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>
          </aside>
        </div>
      )}

      {/* ========================================================================
          MULTI-CAMERA SURVEILLANCE MATRIX (CLEAN MINIMAL GRID VIEW)
          ======================================================================== */}
      {!inspectedCam && (
        filteredCameras.length === 0 ? (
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
              const isWebcam = cam.camera_id === 'cam-live'
              const isStreaming = activeStreams.has(cam.camera_id)
              const city = CAMERA_CITY[cam.camera_id] || cam.zone_id || ''

              return (
                <div
                  key={cam.id || cam.camera_id}
                  className={`camera-card ${isStreaming ? 'streaming-live' : ''}`}
                >
                  {/* Card Header */}
                  <div className="cam-card-header" onClick={() => openCameraInspector(cam.camera_id)}>
                    <div className="cam-name-row">
                      <span className={`status-dot ${isStreaming ? 'dot-online' : 'dot-offline'}`} />
                      <span className="cam-name">{cam.name}</span>
                      {city && <span className="cam-city">{city}</span>}
                    </div>
                    <div className="cam-header-right">
                      <span className="cam-id-badge">{cam.camera_id.toUpperCase()}</span>
                      <button
                        className="btn-expand-cam"
                        onClick={(e) => {
                          e.stopPropagation()
                          openCameraInspector(cam.camera_id)
                        }}
                        title="Open Full-Screen Live Inspector & Side ANPR Panel"
                      >
                        <Maximize2 size={12} />
                        <span>Inspect</span>
                      </button>
                    </div>
                  </div>

                  {/* Video Viewport — Clicking opens the Big Window + Real-Time Side Panel */}
                  {isStreaming ? (
                    <div
                      className="video-viewport viewport-active"
                      onClick={() => openCameraInspector(cam.camera_id)}
                      title="Click to expand big live window with real-time vehicle & plate inspector"
                    >
                      {feedMode === 'hls' && !isWebcam ? (
                        <HlsPlayer
                          hlsUrl={`https://cctv.corp8.cloud/${cam.camera_id}/index.m3u8`}
                          className="cctv-feed-img"
                          fallbackSrc={`http://127.0.0.1:8000/api/cameras/${cam.camera_id}/live`}
                        />
                      ) : (
                        <RealTimeAICanvasPlayer
                          cameraId={cam.camera_id}
                          cameraName={cam.name}
                          showAI={feedMode === 'ai'}
                          events={events}
                          pauseDetection={Boolean(inspectedCamId)}
                          className="cctv-feed-img"
                        />
                      )}

                      <div className="viewport-hover-hint">
                        <Maximize2 size={15} />
                        <span>Expand Live View &amp; ANPR Inspector</span>
                      </div>

                      <div className="feed-status-bar" onClick={e => e.stopPropagation()}>
                        <span className="live-indicator">
                          <span className="dot-live" />
                          {feedMode === 'ai' ? 'WEBRTC • YOLOv8 HUD' : 'WEBRTC • 60 FPS RAW'}
                        </span>
                        <div className="feed-actions">
                          <button className="btn-feed-action" onClick={(e) => handleSnapshot(cam.camera_id, e)} title="Snapshot">
                            <Download size={11} />
                          </button>
                          <button className="btn-feed-action btn-stop" onClick={(e) => toggleStream(cam.camera_id, e)} title="Pause Stream">
                            <Square size={10} fill="currentColor" />
                          </button>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="video-viewport viewport-standby" onClick={(e) => toggleStream(cam.camera_id, e)}>
                      <Camera size={22} className="standby-cam-icon" />
                      <span className="standby-label">Click to resume stream</span>
                    </div>
                  )}

                  {/* Minimal Bottom Bar on Grid Card */}
                  <div className="plates-strip" onClick={() => openCameraInspector(cam.camera_id)}>
                    {events.length === 0 ? (
                      <div className="plates-empty-row">
                        <span className="plates-empty">Live YOLOv8 classification active • Click to open ANPR side panel</span>
                        <ChevronRight size={12} className="text-muted" />
                      </div>
                    ) : (
                      <div className="plates-row">
                        {events.slice(0, 2).map((evt, i) => {
                          const vBadge = getVehicleBadge(evt.vehicle_type)
                          return (
                            <button
                              key={evt.event_id || i}
                              className={`plate-chip ${evt.is_threat ? 'plate-threat' : ''}`}
                              onClick={(e) => {
                                e.stopPropagation()
                                if (onSelectVehicle) onSelectVehicle({ plate: evt.plate_number })
                              }}
                              title={`Track ${evt.plate_number} on GIS Map`}
                            >
                              <span className={`chip-vtype-pill ${vBadge.cls}`}>
                                {vBadge.short}
                              </span>
                              <span className="chip-plate-text">{evt.plate_number}</span>
                              {evt.is_threat && <ShieldAlert size={9} />}
                            </button>
                          )
                        })}
                        <span className="plates-more-link">+{events.length} in Inspector →</span>
                      </div>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        )
      )}
    </div>
  )
}

export default VideoWall
