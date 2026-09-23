import React, { useState, useEffect, useRef } from 'react'
import Hls from 'hls.js'
import {
  Video, Radio, Car, ChevronDown, ChevronUp, ChevronLeft, ChevronRight,
  Navigation, Search, ShieldAlert, Gauge,
  RefreshCw, Settings, Camera, Globe, Key,
  Check, X, Play, Pause, Square, Eye, EyeOff, Download,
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
  customVideoSrc = '',
  highResCapture = false,
  watchlistSet = null,
  onAlertTriggered = null,
}) {
  const videoRef = useRef(null)
  const imgRef = useRef(null)
  const canvasRef = useRef(null)
  const offscreenRef = useRef(null)
  const cropCanvasRef = useRef(null)
  const plateCropCanvasRef = useRef(null)
  const tracksRef = useRef([])
  const targetTracksRef = useRef([])
  const detectInFlightRef = useRef(false)
  const onDetectionsRef = useRef(onRealTimeDetections)
  onDetectionsRef.current = onRealTimeDetections
  const onAlertRef = useRef(onAlertTriggered)
  onAlertRef.current = onAlertTriggered
  const watchlistSetRef = useRef(watchlistSet)
  watchlistSetRef.current = watchlistSet
  const lastAlertNotifyRef = useRef(0)

  const isWebcam = cameraId === 'cam-live'
  // Always try live WebRTC WHEP first; only fall back to backend RTSP stream if WHEP fails
  const [useMjpegFallback, setUseMjpegFallback] = useState(false)
  const [streamStatus, setStreamStatus] = useState(
    customVideoSrc ? 'LOADING PROJECT VIDEO...' : 'CONNECTING LIVE WEBRTC...'
  )

  // Reset MJPEG fallback when camera or customVideoSrc changes
  useEffect(() => {
    setUseMjpegFallback(false)
  }, [cameraId, customVideoSrc, isWebcam])

  // 1. Connect <video> either to Custom Project Video OR to REAL LIVE Sentinel Camera via WebRTC (WHEP)
  useEffect(() => {
    const video = videoRef.current
    if (!video) return

    // CASE A: Custom Project Video Feed (uses identical YOLOv8 + EasyOCR + Watchlist pipeline!)
    if (customVideoSrc) {
      try {
        if (video.srcObject) {
          video.srcObject = null
        }
        video.src = customVideoSrc
        video.loop = true
        video.muted = true
        video.playsInline = true
        video.crossOrigin = 'anonymous'
        video.play().catch(() => {})
        const fname = customVideoSrc.split('=').pop().split('/').pop() || 'PROJECT VIDEO'
        setStreamStatus(`PROJECT VIDEO (${fname.toUpperCase()})`)
      } catch (e) {
        console.error('Custom video load notice:', e)
      }
      return () => {
        try {
          if (video) {
            video.pause()
            video.removeAttribute('src')
            video.load()
          }
        } catch {}
      }
    }

    if (useMjpegFallback) return

    let pc = null
    let localStream = null
    let cancelled = false
    let retryTimer = null

    const startWebRTC = async () => {
      if (cancelled) return

      if (isWebcam && navigator.mediaDevices?.getUserMedia) {
        try {
          const s = await navigator.mediaDevices.getUserMedia({
            video: { width: 1280, height: 720, frameRate: 30 },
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
        const res = await fetch(`/api/cameras/${targetCam}/whep`, {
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
  }, [cameraId, isWebcam, useMjpegFallback, customVideoSrc])

  // 2. Real-Time CUDA YOLOv8 Vehicle + License Plate Detection & EasyOCR Loop
  useEffect(() => {
    if (pauseDetection) {
      return
    }

    let cancelled = false
    let nextTimer = null
    detectInFlightRef.current = false
    const isHdPass = Boolean(highResCapture || customVideoSrc)
    const capW = isHdPass ? 1280 : 640
    const capH = isHdPass ? 720 : 360
    if (!offscreenRef.current || offscreenRef.current.width !== capW) {
      const off = document.createElement('canvas')
      off.width = capW
      off.height = capH
      offscreenRef.current = off
    }
    const offCanvas = offscreenRef.current
    const offCtx = offCanvas.getContext('2d')
    if (offCtx) {
      offCtx.imageSmoothingEnabled = true
      offCtx.imageSmoothingQuality = 'high'
    }

    const scheduleNextPass = (delayMs) => {
      if (cancelled) return
      if (nextTimer) clearTimeout(nextTimer)
      nextTimer = setTimeout(runYoloPass, delayMs)
    }

    const runYoloPass = () => {
      if (cancelled) return
      if (detectInFlightRef.current) {
        scheduleNextPass(25)
        return
      }
      const isImgMode = useMjpegFallback && !customVideoSrc && !isWebcam
      const sourceEl = isImgMode ? imgRef.current : videoRef.current
      if (!sourceEl) {
        scheduleNextPass(80)
        return
      }
      if (isImgMode) {
        if (!sourceEl.complete || sourceEl.naturalWidth === 0) {
          scheduleNextPass(80)
          return
        }
      } else {
        if (sourceEl.readyState < 2 || sourceEl.videoWidth === 0) {
          scheduleNextPass(80)
          return
        }
      }

      detectInFlightRef.current = true
      try {
        offCtx.drawImage(sourceEl, 0, 0, offCanvas.width, offCanvas.height)
        offCanvas.toBlob(
          async (blob) => {
            if (!blob || cancelled) {
              detectInFlightRef.current = false
              scheduleNextPass(40)
              return
            }
            try {
              const targetCam = isWebcam ? 'cam-live' : cameraId
              const srcMode = customVideoSrc ? 'custom' : 'live'
              const resp = await fetch(`/api/cameras/${targetCam}/detect?source=${srcMode}`, {
                method: 'POST',
                headers: { 'Content-Type': 'image/jpeg' },
                body: blob,
              })
              if (resp.ok) {
                const data = await resp.json()
                if (!cancelled && Array.isArray(data.tracks)) {
                  const cw = 640
                  const ch = 360
                  let foundThreatInPass = false
                  const usedPlatesInPass = new Set()

                  const detected = data.tracks.map((t) => {
                    let pText = (t.plate_text || '').toUpperCase()
                    const normP = pText.replace(/[^A-Z0-9]/g, '')
                    if (normP) {
                      if (usedPlatesInPass.has(normP)) {
                        pText = ''
                      } else {
                        usedPlatesInPass.add(normP)
                      }
                    }
                    const wlSet = watchlistSetRef.current
                    const inWl = Boolean(wlSet && normP && pText && wlSet.has(normP))
                    const isThr = Boolean((pText && t.is_threat) || inWl)
                    if (isThr) foundThreatInPass = true

                    let plateRel = null
                    if (Array.isArray(t.plate_bbox) && t.plate_bbox.length === 4) {
                      const vnw = Math.max(0.01, t.x2 - t.x1)
                      const vnh = Math.max(0.01, t.y2 - t.y1)
                      const rx = Math.max(0.0, Math.min(0.92, (t.plate_bbox[0] - t.x1) / vnw))
                      const ry = Math.max(0.0, Math.min(0.95, (t.plate_bbox[1] - t.y1) / vnh))
                      const rw = Math.max(0.10, Math.min(0.95, (t.plate_bbox[2] - t.plate_bbox[0]) / vnw))
                      const rh = Math.max(0.06, Math.min(0.55, (t.plate_bbox[3] - t.plate_bbox[1]) / vnh))
                      plateRel = [rx, ry, rw, rh]
                    }

                    return {
                      tx1: t.x1 * cw,
                      ty1: t.y1 * ch,
                      tx2: t.x2 * cw,
                      ty2: t.y2 * ch,
                      norm_x1: t.x1,
                      norm_y1: t.y1,
                      norm_x2: t.x2,
                      norm_y2: t.y2,
                      plate_bbox: t.plate_bbox || null,
                      plate_rel: plateRel,
                      style: t.style || 'SEDAN',
                      vehicle_type: t.vehicle_type || 'car',
                      conf: t.conf || 88,
                      color: t.color || '#38bdf8',
                      plate_text: pText,
                      is_threat: isThr,
                    }
                  })

                  if (foundThreatInPass && onAlertRef.current) {
                    const nowMs = Date.now()
                    if (nowMs - lastAlertNotifyRef.current > 1500) {
                      lastAlertNotifyRef.current = nowMs
                      onAlertRef.current()
                    }
                  }

                  // Crop high-res vehicle & plate ROI thumbnails directly from native HD video element
                  if (onDetectionsRef.current) {
                    if (!cropCanvasRef.current || cropCanvasRef.current.width !== 240) {
                      const cc = document.createElement('canvas')
                      cc.width = 240
                      cc.height = 152
                      cropCanvasRef.current = cc
                    }
                    if (!plateCropCanvasRef.current || plateCropCanvasRef.current.width !== 210) {
                      const pc = document.createElement('canvas')
                      pc.width = 210
                      pc.height = 62
                      plateCropCanvasRef.current = pc
                    }
                    const cCanvas = cropCanvasRef.current
                    const cCtx = cCanvas.getContext('2d')
                    const pCanvas = plateCropCanvasRef.current
                    const pCtx = pCanvas.getContext('2d')
                    if (cCtx) {
                      cCtx.imageSmoothingEnabled = true
                      cCtx.imageSmoothingQuality = 'high'
                    }
                    if (pCtx) {
                      pCtx.imageSmoothingEnabled = true
                      pCtx.imageSmoothingQuality = 'high'
                    }
                    const srcW = isImgMode ? (sourceEl.naturalWidth || offCanvas.width) : (sourceEl.videoWidth || offCanvas.width)
                    const srcH = isImgMode ? (sourceEl.naturalHeight || offCanvas.height) : (sourceEl.videoHeight || offCanvas.height)

                    const liveInspectorVehicles = detected.slice(0, 8).map((det, idx) => {
                      const sx = Math.max(0, Math.floor(det.norm_x1 * srcW))
                      const sy = Math.max(0, Math.floor(det.norm_y1 * srcH))
                      const sw = Math.max(16, Math.min(srcW - sx, Math.ceil((det.norm_x2 - det.norm_x1) * srcW)))
                      const sh = Math.max(14, Math.min(srcH - sy, Math.ceil((det.norm_y2 - det.norm_y1) * srcH)))

                      let cropUrl = ''
                      let plateCropUrl = ''
                      try {
                        cCtx.fillStyle = '#090b10'
                        cCtx.fillRect(0, 0, cCanvas.width, cCanvas.height)
                        cCtx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, cCanvas.width, cCanvas.height)
                        cropUrl = cCanvas.toDataURL('image/jpeg', 0.92)

                        let psx, psy, psw, psh
                        if (det.plate_bbox && det.plate_bbox.length === 4) {
                          const [pbx1, pby1, pbx2, pby2] = det.plate_bbox
                          psx = Math.max(0, Math.floor(pbx1 * srcW) - 3)
                          psy = Math.max(0, Math.floor(pby1 * srcH) - 2)
                          psw = Math.max(16, Math.min(srcW - psx, Math.ceil((pbx2 - pbx1) * srcW) + 6))
                          psh = Math.max(10, Math.min(srcH - psy, Math.ceil((pby2 - pby1) * srcH) + 4))
                        } else {
                          psx = Math.max(0, Math.floor(sx + sw * 0.14))
                          psy = Math.max(0, Math.floor(sy + sh * 0.52))
                          psw = Math.max(16, Math.min(srcW - psx, Math.ceil(sw * 0.72)))
                          psh = Math.max(10, Math.min(srcH - psy, Math.ceil(sh * 0.42)))
                        }
                        pCtx.fillStyle = '#090b10'
                        pCtx.fillRect(0, 0, pCanvas.width, pCanvas.height)
                        pCtx.drawImage(sourceEl, psx, psy, psw, psh, 0, 0, pCanvas.width, pCanvas.height)
                        plateCropUrl = pCanvas.toDataURL('image/jpeg', 0.94)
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

                  // Match with current tracks & compute velocity vector (ZERO ghost box retention — unmatched old boxes disappear immediately!)
                  const prev = tracksRef.current
                  const usedPrev = new Set()
                  const merged = []

                  for (const det of detected) {
                    const dcx = (det.tx1 + det.tx2) * 0.5
                    const dcy = (det.ty1 + det.ty2) * 0.5
                    let bestIdx = -1
                    let bestDist = 75

                    for (let i = 0; i < prev.length; i++) {
                      if (usedPrev.has(i)) continue
                      const oldTrk = prev[i]
                      if (oldTrk.vehicle_type !== det.vehicle_type) continue
                      const pcx = (oldTrk.tx1 + oldTrk.tx2) * 0.5
                      const pcy = (oldTrk.ty1 + oldTrk.ty2) * 0.5
                      const dist = Math.hypot(dcx - pcx, dcy - pcy)
                      if (dist < bestDist) {
                        bestDist = dist
                        bestIdx = i
                      }
                    }

                    if (bestIdx !== -1) {
                      usedPrev.add(bestIdx)
                      const old = prev[bestIdx]
                      const vx = Math.max(-14, Math.min(14, (det.tx1 - old.tx1) * 0.25))
                      const vy = Math.max(-14, Math.min(14, (det.ty1 - old.ty1) * 0.25))
                      merged.push({
                        ...old,
                        x1: old.x1 * 0.22 + det.tx1 * 0.78,
                        y1: old.y1 * 0.22 + det.ty1 * 0.78,
                        x2: old.x2 * 0.22 + det.tx2 * 0.78,
                        y2: old.y2 * 0.22 + det.ty2 * 0.78,
                        tx1: det.tx1,
                        ty1: det.ty1,
                        tx2: det.tx2,
                        ty2: det.ty2,
                        vx,
                        vy,
                        style: det.style,
                        vehicle_type: det.vehicle_type,
                        conf: det.conf,
                        color: det.color,
                        plate_rel: det.plate_rel || (old.plate_ttl > 0 ? old.plate_rel : null),
                        plate_ttl: det.plate_rel ? 2 : Math.max(0, (old.plate_ttl || 0) - 1),
                        plate_text: det.plate_text || old.plate_text || '',
                        is_threat: Boolean(det.is_threat || (!det.plate_text && old.is_threat)),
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
                        vx: 0,
                        vy: 0,
                        style: det.style,
                        vehicle_type: det.vehicle_type,
                        conf: det.conf,
                        color: det.color,
                        plate_rel: det.plate_rel || null,
                        plate_ttl: det.plate_rel ? 2 : 0,
                        plate_text: det.plate_text || '',
                        is_threat: det.is_threat || false,
                      })
                    }
                  }

                  tracksRef.current = merged
                }
              }
            } catch (e) {
              // Ignore transient fetch errors
            } finally {
              detectInFlightRef.current = false
              scheduleNextPass(highResCapture ? 45 : 175)
            }
          },
          'image/jpeg',
          0.90
        )
      } catch (e) {
        detectInFlightRef.current = false
        scheduleNextPass(60)
      }
    }

    runYoloPass()
    return () => {
      cancelled = true
      if (nextTimer) clearTimeout(nextTimer)
    }
  }, [cameraId, isWebcam, useMjpegFallback, pauseDetection, customVideoSrc, highResCapture])

  // 3. 60 FPS Smooth Tactical HUD & YOLOv8 Bounding Box + Plate Sub-Box Interpolation Canvas
  useEffect(() => {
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
      ctx.strokeStyle = customVideoSrc ? '#a855f7' : '#00a0f0'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(0, 24)
      ctx.lineTo(cw, 24)
      ctx.stroke()

      ctx.font = 'bold 11px "JetBrains Mono", monospace'
      ctx.fillStyle = customVideoSrc ? '#e879f9' : '#00e6ff'
      ctx.fillText(`⚡ ${streamStatus} • ${String(cameraId).toUpperCase()}`, 8, 16)

      const nowStr = new Date().toISOString().slice(11, 19) + ' UTC'
      ctx.fillStyle = '#c8d2dc'
      ctx.fillText(nowStr, cw - 92, 16)

      // Smoothly interpolate & velocity-predict YOLOv8 bounding boxes at 60 FPS with zero lag
      const activeTracks = tracksRef.current
      const renderedPlates = new Set()
      const wlSet = watchlistSetRef.current
      activeTracks.forEach((trk) => {
        trk.tx1 += (trk.vx || 0) * 0.35
        trk.ty1 += (trk.vy || 0) * 0.35
        trk.tx2 += (trk.vx || 0) * 0.35
        trk.ty2 += (trk.vy || 0) * 0.35
        trk.vx = (trk.vx || 0) * 0.88
        trk.vy = (trk.vy || 0) * 0.88

        trk.x1 += (trk.tx1 - trk.x1) * 0.76
        trk.y1 += (trk.ty1 - trk.y1) * 0.76
        trk.x2 += (trk.tx2 - trk.x2) * 0.76
        trk.y2 += (trk.ty2 - trk.y2) * 0.76

        const { x1, y1, x2, y2, style, conf } = trk
        const bw = x2 - x1
        const bh = y2 - y1
        let plateToShow = trk.plate_text || ''
        const normP = String(plateToShow || '').replace(/[^A-Z0-9]/g, '').toUpperCase()
        if (normP) {
          if (renderedPlates.has(normP)) {
            plateToShow = ''
          } else {
            renderedPlates.add(normP)
          }
        }
        const inWl = Boolean(wlSet && normP && plateToShow && wlSet.has(normP))
        const isThreat = Boolean((plateToShow && trk.is_threat) || inWl)
        const boxColor = isThreat ? '#ef4444' : trk.color

        // Main bounding box
        ctx.strokeStyle = boxColor
        ctx.lineWidth = isThreat ? 2.6 : 2.0
        ctx.strokeRect(x1, y1, bw, bh)

        // Draw License Plate Sub-Box anchored to the vehicle's live 60 FPS (x1, y1, bw, bh) so it NEVER freezes!
        if (trk.plate_rel && trk.plate_rel.length === 4) {
          const [rx, ry, rw, rh] = trk.plate_rel
          const px = x1 + rx * bw
          const py = y1 + ry * bh
          const pw = Math.max(14, rw * bw)
          const ph = Math.max(7, rh * bh)
          ctx.strokeStyle = isThreat ? '#ff2a2a' : '#00ff9d'
          ctx.lineWidth = 1.8
          ctx.strokeRect(px, py, pw, ph)
        }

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

        // Classification + Plate Badge
        const label = plateToShow
          ? `${isThreat ? '🚨 ' : ''}[${style} ${conf}%] ${plateToShow}`
          : `[${style} ${conf}%]`
        ctx.font = 'bold 11px "JetBrains Mono", monospace'
        const textWidth = ctx.measureText(label).width
        const tagY = Math.max(26, y1 - 4)

        ctx.fillStyle = isThreat ? 'rgba(153, 27, 27, 0.94)' : 'rgba(10, 14, 24, 0.90)'
        ctx.fillRect(x1, tagY - 14, textWidth + 10, 16)
        ctx.strokeStyle = boxColor
        ctx.lineWidth = 1
        ctx.strokeRect(x1, tagY - 14, textWidth + 10, 16)

        ctx.fillStyle = isThreat ? '#ffffff' : boxColor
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
      ctx.fillText(`YOLOv8 + PLATE DETECTOR + EasyOCR • ${activeTracks.length} VEHICLES TRACKED`, 8, ch - 6)
    }

    animId = requestAnimationFrame(renderLoop)
    return () => {
      if (animId) cancelAnimationFrame(animId)
    }
  }, [cameraId, showAI, useMjpegFallback, streamStatus, customVideoSrc])

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', backgroundColor: '#070d18', overflow: 'hidden' }}>
      {useMjpegFallback && !customVideoSrc && !isWebcam ? (
        <img
          ref={imgRef}
          crossOrigin="anonymous"
          src={`/api/cameras/${cameraId}/raw`}
          alt={cameraName || cameraId}
          className={className}
          onLoad={() => setStreamStatus('REAL LIVE RTSP • SENTINEL GRID')}
          style={{ objectFit: 'cover', width: '100%', height: '100%', display: 'block' }}
        />
      ) : (
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          className={className}
          style={{ objectFit: 'cover', width: '100%', height: '100%', display: 'block' }}
        />
      )}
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

function VideoWall({ cameras = [], watchlist = [], onSelectVehicle, onRefreshCameras, onAlertTriggered }) {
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
  const [groqApiKey, setGroqApiKey] = useState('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')
  const [saveStatus, setSaveStatus] = useState('')
  const [activeStreams, setActiveStreams] = useState(new Set())
  const [multiStreamEnabled, setMultiStreamEnabled] = useState(true)
  const [singleFeedOnly, setSingleFeedOnly] = useState(false)
  const [singleFeedCamId, setSingleFeedCamId] = useState('cam-live')
  const [allFeedsStopped, setAllFeedsStopped] = useState(false)
  const [feedMode, setFeedMode] = useState('ai')
  const [currentPage, setCurrentPage] = useState(1)
  const [pageSize, setPageSize] = useState(6)
  const lastCaptureTimeRef = useRef(0)

  // Custom Project Videos State (uses identical YOLOv8 + Plate Detector + EasyOCR + Watchlist pipeline)
  const [customVideoMode, setCustomVideoMode] = useState(false)
  const [projectVideos, setProjectVideos] = useState([])
  const [defaultCustomVideo, setDefaultCustomVideo] = useState('')
  const [cameraCustomVideos, setCameraCustomVideos] = useState({})
  const [projectFolderPath, setProjectFolderPath] = useState('c:\\Hackathon\\custom_feeds')
  const [showCustomVideosModal, setShowCustomVideosModal] = useState(false)
  const [uploadingVideo, setUploadingVideo] = useState(false)
  const [customVideoStatusMsg, setCustomVideoStatusMsg] = useState('')
  const fileInputRef = useRef(null)

  // 30-Camera Vehicle & Plate Captures Folder State (`c:\Hackathon\captured_vehicles\cam01..cam30`)
  const [showCapturesModal, setShowCapturesModal] = useState(false)
  const [captureSourceMode, setCaptureSourceMode] = useState('live')
  const [captureRootFolder, setCaptureRootFolder] = useState('c:\\Hackathon\\captured_vehicles')
  const [liveTotalCount, setLiveTotalCount] = useState(0)
  const [customTotalCount, setCustomTotalCount] = useState(0)
  const [capturedFolders, setCapturedFolders] = useState([])
  const [capturedItems, setCapturedItems] = useState([])
  const [selectedCaptureCam, setSelectedCaptureCam] = useState('all')
  const [capturesOnlyPlates, setCapturesOnlyPlates] = useState(false)

  const normalizeCaptureCamForSource = (camId, srcMode) => {
    if (!camId || camId === 'all') return 'all'
    if (srcMode === 'custom') {
      const m = String(camId).match(/^cam(\d+)$/i)
      if (m) {
        const num = parseInt(m[1], 10)
        const slot = ((num - 1) % 10) + 1
        return `cam${String(slot).padStart(2, '0')}`
      }
    }
    return camId
  }

  const fetchCapturedFrames = async (camFilter = selectedCaptureCam, srcMode = captureSourceMode) => {
    try {
      const normalizedCam = normalizeCaptureCamForSource(camFilter || 'all', srcMode || 'live')
      const res = await fetch(
        `/api/captures?source=${encodeURIComponent(srcMode || 'live')}&camera_id=${encodeURIComponent(normalizedCam)}&limit=90`
      )
      if (res.ok) {
        const data = await res.json()
        if (data.root_folder) setCaptureRootFolder(data.root_folder)
        if (typeof data.live_total_count === 'number') setLiveTotalCount(data.live_total_count)
        if (typeof data.custom_total_count === 'number') setCustomTotalCount(data.custom_total_count)
        if (Array.isArray(data.folders)) setCapturedFolders(data.folders)
        if (Array.isArray(data.captures)) setCapturedItems(data.captures)
      }
    } catch (err) {
      // ignore
    }
  }

  const watchlistSet = React.useMemo(() => {
    return new Set(
      (watchlist || [])
        .map(w => String(w.plate_number || '').replace(/[^A-Z0-9]/g, '').toUpperCase())
        .filter(Boolean)
    )
  }, [watchlist])

  const fetchCustomFeeds = async () => {
    try {
      const res = await fetch('/api/custom-feeds')
      if (res.ok) {
        const data = await res.json()
        const isCustom = Boolean(data.enabled)
        setCustomVideoMode(isCustom)
        setCaptureSourceMode(isCustom ? 'custom' : 'live')
        setDefaultCustomVideo(data.default_video || '')
        setCameraCustomVideos(data.camera_videos || {})
        if (data.project_folder) setProjectFolderPath(data.project_folder)
        if (Array.isArray(data.videos)) setProjectVideos(data.videos)
      }
    } catch (err) {
      // ignore
    }
  }

  useEffect(() => {
    fetchCustomFeeds()
  }, [])

  useEffect(() => {
    fetchCapturedFrames(selectedCaptureCam, captureSourceMode)
    const capInterval = setInterval(() => {
      fetchCapturedFrames(selectedCaptureCam, captureSourceMode)
    }, 4000)
    return () => clearInterval(capInterval)
  }, [selectedCaptureCam, captureSourceMode])

  const applyCustomFeedSelection = async ({ enabled, default_video, camera_id, video_path, apply_all = false }) => {
    try {
      const res = await fetch('/api/custom-feeds/select', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled, default_video, camera_id, video_path, apply_all }),
      })
      if (res.ok) {
        const data = await res.json()
        const isCustom = Boolean(data.enabled)
        const nextSrcMode = isCustom ? 'custom' : 'live'
        setCustomVideoMode(isCustom)
        setCaptureSourceMode(nextSrcMode)
        setSelectedCaptureCam('all')
        fetchCapturedFrames('all', nextSrcMode)
        setDefaultCustomVideo(data.default_video || '')
        setCameraCustomVideos(data.camera_videos || {})
        if (Array.isArray(data.videos)) setProjectVideos(data.videos)
        setCustomVideoStatusMsg(
          data.enabled
            ? `Active: Running ANPR + Watchlist pipeline on project video(s)`
            : `Switched back to Live Camera Grid`
        )
        setTimeout(() => setCustomVideoStatusMsg(''), 3500)
      }
    } catch (e) {
      setCustomVideoStatusMsg('Error updating custom video feed')
    }
  }

  const handleUploadProjectVideo = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setUploadingVideo(true)
    setCustomVideoStatusMsg(`Uploading ${file.name} to custom_feeds/...`)
    try {
      const res = await fetch(`/api/custom-feeds/upload?filename=${encodeURIComponent(file.name)}`, {
        method: 'POST',
        headers: { 'Content-Type': file.type || 'application/octet-stream' },
        body: file,
      })
      if (res.ok) {
        const data = await res.json()
        if (Array.isArray(data.videos)) setProjectVideos(data.videos)
        // Automatically activate the uploaded video!
        await applyCustomFeedSelection({
          enabled: true,
          default_video: data.rel_path,
          camera_id: inspectedCamId || undefined,
          video_path: data.rel_path,
          apply_all: !inspectedCamId,
        })
        setCustomVideoStatusMsg(`✅ Added "${data.filename}" to custom_feeds/ and activated AI pipeline!`)
      } else {
        setCustomVideoStatusMsg('Upload failed')
      }
    } catch (err) {
      setCustomVideoStatusMsg('Error uploading video file')
    } finally {
      setUploadingVideo(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const getCustomVideoUrlForCamera = (cameraId) => {
    const specific = cameraCustomVideos[cameraId]
    if (specific) {
      return `/api/custom-feeds/stream?path=${encodeURIComponent(specific)}`
    }
    if (!customVideoMode) return ''
    if (defaultCustomVideo) {
      return `/api/custom-feeds/stream?path=${encodeURIComponent(defaultCustomVideo)}`
    }
    if (projectVideos.length > 0) {
      const userVids = projectVideos.filter(v => v.is_custom_folder)
      const pool = userVids.length > 0 ? userVids : projectVideos
      const num = parseInt(String(cameraId || '1').replace(/\D/g, ''), 10) || 1
      const chosen = pool[(num - 1) % pool.length]
      return `/api/custom-feeds/stream?path=${encodeURIComponent(chosen.rel_path)}`
    }
    return ''
  }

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
    setAllFeedsStopped(false)
    if (singleFeedOnly) {
      setSingleFeedCamId(cameraId)
      setActiveStreams(new Set([cameraId]))
      fetch(`/api/feeds/single-mode?enabled=true&camera_id=${encodeURIComponent(cameraId)}`, { method: 'POST' }).catch(() => {})
    } else {
      setActiveStreams(prev => {
        const next = new Set(prev)
        next.add(cameraId)
        return next
      })
    }
    setLiveFrameVehicles([])
    setInspectedCamId(cameraId)
  }

  const handleStopAllFeeds = async () => {
    setAllFeedsStopped(true)
    setActiveStreams(new Set())
    setLiveFrameVehicles([])
    try {
      await fetch('/api/feeds/stop-all', { method: 'POST' })
    } catch {
      // ignore network error
    }
  }

  const handleResumeAllFeeds = async () => {
    setAllFeedsStopped(false)
    if (singleFeedOnly) {
      const targetCam = inspectedCamId || singleFeedCamId || displayCameras[0]?.camera_id || 'cam-live'
      setSingleFeedCamId(targetCam)
      setActiveStreams(new Set([targetCam]))
      try {
        await fetch(`/api/feeds/resume?camera_id=${encodeURIComponent(targetCam)}`, { method: 'POST' })
      } catch {
        // ignore
      }
    } else {
      setActiveStreams(new Set(displayCameras.map(c => c.camera_id)))
      try {
        await fetch('/api/feeds/resume', { method: 'POST' })
      } catch {
        // ignore
      }
    }
  }

  const handleToggleSingleFeedOnly = async () => {
    const nextSingle = !singleFeedOnly
    setSingleFeedOnly(nextSingle)
    if (nextSingle) {
      const targetCam = inspectedCamId || singleFeedCamId || Array.from(activeStreams)[0] || displayCameras[0]?.camera_id || 'cam-live'
      setAllFeedsStopped(false)
      setMultiStreamEnabled(false)
      setSingleFeedCamId(targetCam)
      setActiveStreams(new Set([targetCam]))
      setInspectedCamId(targetCam)
      try {
        await fetch(`/api/feeds/single-mode?enabled=true&camera_id=${encodeURIComponent(targetCam)}`, { method: 'POST' })
      } catch {
        // ignore
      }
    } else {
      setMultiStreamEnabled(true)
      if (!allFeedsStopped) {
        setActiveStreams(new Set(displayCameras.map(c => c.camera_id)))
      }
      try {
        await fetch('/api/feeds/single-mode?enabled=false', { method: 'POST' })
      } catch {
        // ignore
      }
    }
  }

  const handleSelectSingleFeedCamera = async (cameraId) => {
    if (!cameraId) return
    setAllFeedsStopped(false)
    setSingleFeedCamId(cameraId)
    setActiveStreams(new Set([cameraId]))
    if (inspectedCamId || singleFeedOnly) {
      setInspectedCamId(cameraId)
    }
    try {
      await fetch(`/api/feeds/single-mode?enabled=true&camera_id=${encodeURIComponent(cameraId)}`, { method: 'POST' })
    } catch {
      // ignore
    }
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
    if (allFeedsStopped) return
    const targetCams = zone === 'ALL' ? cameras : cameras.filter(c => c.zone_id === zone)
    if (singleFeedOnly) {
      const firstCam = targetCams[0]?.camera_id || singleFeedCamId
      if (firstCam) handleSelectSingleFeedCamera(firstCam)
      return
    }
    setActiveStreams(new Set(targetCams.map(c => c.camera_id)))
  }

  const toggleStream = (cameraId, e) => {
    if (e) e.stopPropagation()
    if (allFeedsStopped) {
      setAllFeedsStopped(false)
      setSingleFeedCamId(cameraId)
      setActiveStreams(new Set([cameraId]))
      fetch(`/api/feeds/resume?camera_id=${encodeURIComponent(cameraId)}`, { method: 'POST' }).catch(() => {})
      return
    }
    if (singleFeedOnly) {
      if (activeStreams.has(cameraId)) {
        handleStopAllFeeds()
      } else {
        handleSelectSingleFeedCamera(cameraId)
      }
      return
    }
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
    if (allFeedsStopped) return
    if (singleFeedOnly) {
      const targetCam = inspectedCamId || singleFeedCamId || displayCameras[0]?.camera_id
      if (targetCam) {
        setActiveStreams(new Set([targetCam]))
      }
      return
    }
    if (displayCameras.length > 0) {
      setActiveStreams(prev => {
        const next = new Set(prev)
        displayCameras.forEach(c => next.add(c.camera_id))
        return next
      })
    }
  }, [currentPage, pageSize, selectedZone, cameras.length, allFeedsStopped, singleFeedOnly])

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
    const id = setInterval(fetchCameraEvents, inspectedCamId ? 1500 : 3000)
    return () => clearInterval(id)
  }, [selectedZone, cameras.length, currentPage, pageSize, inspectedCamId])

  const handleManualRefresh = async () => {
    setIsRefreshing(true)
    await fetchCameraEvents()
    await fetchCustomFeeds()
    setTimeout(() => setIsRefreshing(false), 400)
  }

  const handleSaveSettings = async (mode) => {
    setSaveStatus('Saving & Connecting...')
    const cleanEmail = sentinelEmail.replace('%40', '@').trim()
    try {
      const res = await fetch(`/api/settings/live-source?groq_api_key=${encodeURIComponent(groqApiKey.trim())}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode, sentinel_email: cleanEmail, sentinel_password: sentinelPassword, custom_rtsp_url: customRtspUrl }),
      })
      if (res.ok) {
        setSentinelEmail(cleanEmail)
        setSaveStatus('Connected & Groq Vision Active!')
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
      const normP = String(ev.plate_number || '').replace(/[^A-Z0-9]/g, '').toUpperCase()
      const isThr = Boolean(ev.is_threat || (normP && watchlistSet.has(normP)))
      list.push({
        id: ev.event_id || `ev-${ev.plate_number}-${ev.detected_at}`,
        plate_number: ev.plate_number || '',
        style: ev.model ? ev.model.split('(')[0].trim() : getVehicleBadge(ev.vehicle_type).label,
        vehicle_type: ev.vehicle_type || 'car',
        conf: ev.confidence ? Math.round(ev.confidence * 100) : 92,
        speed_kmh: ev.speed_kmh || 48,
        is_threat: isThr,
        detected_at: ev.detected_at,
        cropUrl: '',
        plateCropUrl: '',
        verifiedOcr: Boolean(ev.plate_number),
      })
    }

    for (const sItem of inspectedSessionItems) {
      if (sItem.plate_number && seenPlates.has(sItem.plate_number)) continue
      if (sItem.plate_number) seenPlates.add(sItem.plate_number)
      const normP = String(sItem.plate_number || '').replace(/[^A-Z0-9]/g, '').toUpperCase()
      const isThr = Boolean(sItem.is_threat || (normP && watchlistSet.has(normP)))
      list.push({
        id: sItem.log_id,
        plate_number: sItem.plate_number || '',
        style: sItem.style,
        vehicle_type: sItem.vehicle_type,
        conf: sItem.conf,
        speed_kmh: null,
        is_threat: isThr,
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
  }, [inspectedCamId, inspectedBackendEvents, inspectedSessionItems, sideFilterMode, filterSearch, watchlistSet])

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
        <div className="vw-header-main-row">
          <div className="vw-title">
            {inspectedCam ? (
              <button className="btn-back-grid" onClick={() => setInspectedCamId(null)}>
                <ArrowLeft size={14} />
                <span>Grid Overview</span>
              </button>
            ) : (
              <div className="vw-title-badge">
                <Video size={14} className="text-cyan" />
                <span>Surveillance Matrix</span>
              </div>
            )}
            <span className="vw-subtitle-hint">
              {inspectedCam
                ? `Focused Node: ${inspectedCam.name} (${CAMERA_CITY[inspectedCam.camera_id] || inspectedCam.zone_id || 'Gujarat'})`
                : 'Click any camera window to open Full-Screen Live Inspector & Real-Time ANPR Stream'}
            </span>
          </div>

          <div className="vw-controls">
            {/* Primary Operational Controls Group */}
            <div className="cmd-btn-group">
              <button
                onClick={() => {
                  fetchCustomFeeds()
                  setShowCustomVideosModal(true)
                }}
                className={`cmd-btn ${customVideoMode ? 'cmd-btn--violet-active' : 'cmd-btn--secondary'}`}
                title="Use your own videos placed in project (custom_feeds/) with the full YOLOv8 + EasyOCR + Watchlist pipeline"
              >
                <Play size={13} fill="currentColor" />
                <span>My Project Videos</span>
                <span className={`cmd-badge ${customVideoMode ? 'cmd-badge--violet' : 'cmd-badge--cyan'}`}>
                  {customVideoMode ? 'ACTIVE' : projectVideos.length}
                </span>
              </button>

              {customVideoMode && (
                <button
                  onClick={() => applyCustomFeedSelection({ enabled: false, default_video: '', apply_all: true })}
                  className="cmd-btn cmd-btn--danger-outline"
                  title="Switch back to Live Sentinel WebRTC Camera Feeds"
                >
                  <span>Switch to Live Feed</span>
                </button>
              )}

              <button
                onClick={() => {
                  const targetSrc = customVideoMode ? 'custom' : captureSourceMode
                  const targetCam = normalizeCaptureCamForSource(inspectedCamId || selectedCaptureCam || 'all', targetSrc)
                  setCaptureSourceMode(targetSrc)
                  setSelectedCaptureCam(targetCam)
                  fetchCapturedFrames(targetCam, targetSrc)
                  setShowCapturesModal(true)
                }}
                className="cmd-btn cmd-btn--emerald-subtle"
                title="Browse camera folders containing captured vehicle appearances & 4x super-resolved plates"
              >
                <Camera size={13} />
                <span>{customVideoMode ? 'Custom Cam Captures' : '30-Cam Captures'}</span>
                <span className="cmd-badge cmd-badge--emerald">
                  {customVideoMode
                    ? (customTotalCount || capturedFolders.reduce((s, f) => s + (f.total_captures || 0), 0))
                    : (liveTotalCount || capturedFolders.reduce((s, f) => s + (f.total_captures || 0), 0))}
                </span>
              </button>

              <button
                onClick={handleToggleSingleFeedOnly}
                className={`cmd-btn ${singleFeedOnly ? 'cmd-btn--active' : 'cmd-btn--secondary'}`}
                title="Single Feed Only mode: run and display only 1 selected camera feed at a time (stops all other custom & live feeds)"
              >
                <Maximize2 size={13} />
                <span>{singleFeedOnly ? 'Single Feed: ON' : 'Single Feed Only'}</span>
              </button>

              {singleFeedOnly && (
                <select
                  value={inspectedCamId || singleFeedCamId || displayCameras[0]?.camera_id || 'cam-live'}
                  onChange={(e) => handleSelectSingleFeedCamera(e.target.value)}
                  className="cmd-select"
                  title="Select which single feed (Custom Video or Live Camera) is active"
                >
                  {cameras.map(c => {
                    const hasCustom = Boolean(getCustomVideoUrlForCamera(c.camera_id))
                    return (
                      <option key={c.camera_id} value={c.camera_id}>
                        {c.camera_id.toUpperCase()} {hasCustom ? '[CUSTOM VIDEO]' : '[LIVE]'} — {c.name}
                      </option>
                    )
                  })}
                </select>
              )}

              <button
                onClick={allFeedsStopped ? handleResumeAllFeeds : handleStopAllFeeds}
                className={`cmd-btn ${allFeedsStopped ? 'cmd-btn--success' : 'cmd-btn--danger'}`}
                title={
                  allFeedsStopped
                    ? 'Resume active camera feed(s)'
                    : 'Immediately stop ALL feeds at once (both Custom Video Feeds and Live Camera Feeds)'
                }
              >
                {allFeedsStopped ? <Play size={13} /> : <Pause size={13} />}
                <span>{allFeedsStopped ? 'Resume Feeds' : 'Stop All Feeds'}</span>
              </button>
            </div>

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
              <div className="vw-pagination">
                <button
                  className="btn-icon-ghost"
                  disabled={currentPage <= 1}
                  onClick={() => setCurrentPage(p => Math.max(1, p - 1))}
                  title="Previous Page"
                >
                  <ChevronLeft size={14} />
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
                  <ChevronRight size={14} />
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
            )}

            <div className="vw-utility-actions">
              <button className="btn-icon-ghost" onClick={() => setShowSettingsModal(true)} title="Stream Source Settings">
                <Settings size={14} />
              </button>
              <button className={`btn-icon-ghost ${isRefreshing ? 'spin' : ''}`} onClick={handleManualRefresh} title="Refresh ANPR Logs">
                <RefreshCw size={14} />
              </button>
            </div>
          </div>
        </div>

        {!inspectedCam && (
          <div className="vw-header-zone-row">
            <span className="zone-filter-label">SECTOR FILTER</span>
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
          </div>
        )}
      </div>

      {/* Custom Project Video Feeds Modal */}
      {showCustomVideosModal && (
        <div className="modal-overlay" onClick={() => setShowCustomVideosModal(false)}>
          <div
            className="modal-card"
            style={{ maxWidth: '640px', width: '94%' }}
            onClick={e => e.stopPropagation()}
          >
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Video size={16} className="text-cyan" />
                <span className="modal-title">My Project Video Feeds (Full AI + ANPR + Watchlist Pipeline)</span>
              </div>
              <button className="btn-icon-ghost" onClick={() => setShowCustomVideosModal(false)}>
                <X size={16} />
              </button>
            </div>

            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div
                style={{
                  background: 'rgba(15, 23, 42, 0.9)',
                  border: '1px solid rgba(56, 189, 248, 0.25)',
                  borderRadius: '8px',
                  padding: '12px',
                  fontSize: '12px',
                  color: '#cbd5e1',
                  lineHeight: 1.5,
                }}
              >
                <div>
                  Place your `.mp4`, `.mov`, `.avi`, or `.mkv` videos inside your project folder:{' '}
                  <code style={{ color: '#38bdf8', fontWeight: 700 }}>{projectFolderPath}</code> (or click{' '}
                  <strong>Upload Video to Project</strong> below).
                </div>
                <div style={{ marginTop: '4px', color: '#94a3b8' }}>
                  All selected project videos run through the <strong>exact same pipeline</strong> as live feeds:
                  60 FPS YOLOv8 vehicle classification, YOLOv8 license plate detector, EasyOCR number plate capture,
                  GIS map tracking, and instant <strong>Watchlist Threat Alerts</strong>.
                </div>
              </div>

              {/* Action Buttons Bar */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px', alignItems: 'center', justifyContent: 'space-between' }}>
                <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="video/mp4,video/webm,video/quicktime,video/x-msvideo,video/x-matroska,video/*"
                    style={{ display: 'none' }}
                    onChange={handleUploadProjectVideo}
                  />
                  <button
                    className="btn-modal-action"
                    style={{ width: 'auto', padding: '7px 14px', margin: 0 }}
                    disabled={uploadingVideo}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    {uploadingVideo ? 'Uploading...' : '+ Upload / Add Video to Project'}
                  </button>

                  <button
                    onClick={fetchCustomFeeds}
                    style={{
                      padding: '7px 12px',
                      borderRadius: '6px',
                      background: 'rgba(30, 41, 59, 0.9)',
                      border: '1px solid rgba(148, 163, 184, 0.3)',
                      color: '#e2e8f0',
                      fontSize: '12px',
                      cursor: 'pointer',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '5px',
                    }}
                  >
                    <RefreshCw size={12} /> Rescan Folder
                  </button>
                </div>

                <div style={{ display: 'flex', gap: '8px' }}>
                  {customVideoMode || Object.keys(cameraCustomVideos).length > 0 ? (
                    <button
                      onClick={() => applyCustomFeedSelection({ enabled: false, default_video: '', apply_all: true })}
                      style={{
                        padding: '7px 12px',
                        borderRadius: '6px',
                        background: 'rgba(153, 27, 27, 0.4)',
                        border: '1px solid #ef4444',
                        color: '#fecaca',
                        fontSize: '12px',
                        fontWeight: 600,
                        cursor: 'pointer',
                      }}
                    >
                      🔴 Restore Live Camera Grid (WebRTC)
                    </button>
                  ) : (
                    <button
                      onClick={() =>
                        applyCustomFeedSelection({
                          enabled: true,
                          default_video: projectVideos[0]?.rel_path || 'backend/assets/cars.mp4',
                          apply_all: true,
                        })
                      }
                      style={{
                        padding: '7px 12px',
                        borderRadius: '6px',
                        background: 'rgba(147, 51, 234, 0.35)',
                        border: '1px solid #c084fc',
                        color: '#f3e8ff',
                        fontSize: '12px',
                        fontWeight: 700,
                        cursor: 'pointer',
                      }}
                    >
                      🎬 Activate Project Videos Mode
                    </button>
                  )}
                </div>
              </div>

              {customVideoStatusMsg && (
                <div
                  style={{
                    padding: '8px 12px',
                    borderRadius: '6px',
                    background: 'rgba(16, 185, 129, 0.15)',
                    border: '1px solid rgba(16, 185, 129, 0.4)',
                    color: '#6ee7b7',
                    fontSize: '12px',
                    fontWeight: 600,
                  }}
                >
                  {customVideoStatusMsg}
                </div>
              )}

              {/* Video List */}
              <div
                style={{
                  maxHeight: '310px',
                  overflowY: 'auto',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '8px',
                  paddingRight: '4px',
                }}
              >
                {projectVideos.length === 0 ? (
                  <div className="side-empty-box">
                    No video files found yet. Place `.mp4` videos in <code>{projectFolderPath}</code> or click "+ Upload / Add Video to Project".
                  </div>
                ) : (
                  projectVideos.map((vid) => {
                    const isGlobalSelected = customVideoMode && defaultCustomVideo === vid.rel_path
                    const targetCamId = inspectedCamId || 'cam01'
                    const isCamSelected = cameraCustomVideos[targetCamId] === vid.rel_path

                    return (
                      <div
                        key={vid.id}
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          padding: '10px 12px',
                          borderRadius: '8px',
                          background: isGlobalSelected || isCamSelected ? 'rgba(88, 28, 135, 0.32)' : 'rgba(15, 23, 42, 0.75)',
                          border: isGlobalSelected || isCamSelected ? '1px solid #c084fc' : '1px solid rgba(51, 65, 85, 0.7)',
                        }}
                      >
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <span style={{ fontWeight: 700, color: '#f8fafc', fontSize: '13px' }}>{vid.filename}</span>
                            <span
                              style={{
                                fontSize: '10px',
                                padding: '1px 6px',
                                borderRadius: '4px',
                                background: vid.is_custom_folder ? 'rgba(168, 85, 247, 0.25)' : 'rgba(56, 189, 248, 0.15)',
                                color: vid.is_custom_folder ? '#e9d5ff' : '#7dd3fc',
                                border: '1px solid rgba(255,255,255,0.12)',
                              }}
                            >
                              {vid.folder}
                            </span>
                            <span style={{ fontSize: '11px', color: '#94a3b8' }}>{vid.size_mb} MB</span>
                          </div>
                          <span style={{ fontSize: '11px', color: '#64748b', fontFamily: 'monospace' }}>{vid.rel_path}</span>
                        </div>

                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <button
                            onClick={() =>
                              applyCustomFeedSelection({
                                enabled: customVideoMode,
                                camera_id: targetCamId,
                                video_path: vid.rel_path,
                              })
                            }
                            style={{
                              padding: '5px 10px',
                              borderRadius: '5px',
                              fontSize: '11px',
                              fontWeight: 600,
                              cursor: 'pointer',
                              border: isCamSelected ? '1px solid #34d399' : '1px solid rgba(56, 189, 248, 0.4)',
                              background: isCamSelected ? 'rgba(6, 78, 59, 0.65)' : 'rgba(15, 23, 42, 0.9)',
                              color: isCamSelected ? '#6ee7b7' : '#38bdf8',
                            }}
                            title={`Play this video on ${targetCamId.toUpperCase()} with full AI + ANPR pipeline`}
                          >
                            {isCamSelected ? `✓ On ${targetCamId.toUpperCase()}` : `Use on ${targetCamId.toUpperCase()}`}
                          </button>

                          <button
                            onClick={() =>
                              applyCustomFeedSelection({
                                enabled: true,
                                default_video: vid.rel_path,
                                video_path: vid.rel_path,
                                apply_all: true,
                              })
                            }
                            style={{
                              padding: '5px 10px',
                              borderRadius: '5px',
                              fontSize: '11px',
                              fontWeight: 700,
                              cursor: 'pointer',
                              border: isGlobalSelected ? '1px solid #c084fc' : '1px solid rgba(168, 85, 247, 0.5)',
                              background: isGlobalSelected ? '#9333ea' : 'rgba(147, 51, 234, 0.25)',
                              color: '#fff',
                            }}
                          >
                            {isGlobalSelected ? '★ Active on Grid' : 'Play on All Cameras'}
                          </button>
                        </div>
                      </div>
                    )
                  })
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 30-Camera Vehicle & Plate Captures Modal (`c:\Hackathon\captured_vehicles\cam01..cam30`) */}
      {showCapturesModal && (
        <div className="modal-overlay" onClick={() => setShowCapturesModal(false)}>
          <div
            className="modal-card"
            style={{ maxWidth: '920px', width: '96%' }}
            onClick={e => e.stopPropagation()}
          >
            <div className="modal-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <Camera size={16} style={{ color: '#34d399' }} />
                <span className="modal-title">
                  30-Camera Vehicle &amp; 4x Enhanced Plate Captures ({captureRootFolder})
                </span>
              </div>
              <button className="btn-icon-ghost" onClick={() => setShowCapturesModal(false)}>
                <X size={16} />
              </button>
            </div>

            <div className="modal-body" style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {/* Source Mode Switcher: Live Feed Captures (30 Cams + Live) vs Custom Video Feed Captures (10 Cams + Live) */}
              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                <button
                  onClick={() => {
                    setCaptureSourceMode('live')
                    setSelectedCaptureCam('all')
                    fetchCapturedFrames('all', 'live')
                  }}
                  style={{
                    flex: 1,
                    padding: '9px 14px',
                    borderRadius: '8px',
                    fontSize: '12px',
                    fontWeight: 700,
                    cursor: 'pointer',
                    border: captureSourceMode === 'live' ? '1.5px solid #34d399' : '1px solid rgba(71, 85, 105, 0.6)',
                    background: captureSourceMode === 'live' ? 'rgba(6, 78, 59, 0.55)' : 'rgba(15, 23, 42, 0.75)',
                    color: captureSourceMode === 'live' ? '#ecfdf5' : '#94a3b8',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                  }}
                >
                  <span>🔴 Live Camera Feed Captures (30 Cams + cam-live)</span>
                  <span style={{ background: 'rgba(16, 185, 129, 0.25)', padding: '2px 8px', borderRadius: '99px', color: '#6ee7b7' }}>
                    {liveTotalCount} saved
                  </span>
                </button>

                <button
                  onClick={() => {
                    setCaptureSourceMode('custom')
                    setSelectedCaptureCam('all')
                    fetchCapturedFrames('all', 'custom')
                  }}
                  style={{
                    flex: 1,
                    padding: '9px 14px',
                    borderRadius: '8px',
                    fontSize: '12px',
                    fontWeight: 700,
                    cursor: 'pointer',
                    border: captureSourceMode === 'custom' ? '1.5px solid #c084fc' : '1px solid rgba(71, 85, 105, 0.6)',
                    background: captureSourceMode === 'custom' ? 'rgba(88, 28, 135, 0.55)' : 'rgba(15, 23, 42, 0.75)',
                    color: captureSourceMode === 'custom' ? '#f3e8ff' : '#94a3b8',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                  }}
                >
                  <span>🎬 Custom Feed Captures (cam_custom_feed: 10 Cams + cam-live)</span>
                  <span style={{ background: 'rgba(168, 85, 247, 0.28)', padding: '2px 8px', borderRadius: '99px', color: '#e9d5ff' }}>
                    {customTotalCount} saved
                  </span>
                </button>
              </div>

              <div
                style={{
                  background: 'rgba(15, 23, 42, 0.9)',
                  border: captureSourceMode === 'custom' ? '1px solid rgba(192, 132, 252, 0.35)' : '1px solid rgba(16, 185, 129, 0.3)',
                  borderRadius: '8px',
                  padding: '10px 12px',
                  fontSize: '12px',
                  color: '#cbd5e1',
                  display: 'flex',
                  flexWrap: 'wrap',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: '10px',
                }}
              >
                <div>
                  <div>
                    {captureSourceMode === 'custom' ? (
                      <>
                        Custom video feed folders (<code style={{ color: '#c084fc' }}>cam01</code> …{' '}
                        <code style={{ color: '#c084fc' }}>cam10</code> + <code style={{ color: '#c084fc' }}>cam-live</code>) stored inside:{' '}
                      </>
                    ) : (
                      <>
                        Live camera folders (<code style={{ color: '#34d399' }}>cam01</code> …{' '}
                        <code style={{ color: '#34d399' }}>cam30</code> + <code style={{ color: '#34d399' }}>cam-live</code>) stored inside:{' '}
                      </>
                    )}
                    <code style={{ color: '#38bdf8', fontWeight: 700 }}>
                      {selectedCaptureCam === 'all'
                        ? captureRootFolder
                        : `${captureRootFolder}\\${selectedCaptureCam}`}
                    </code>
                  </div>
                  <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '3px' }}>
                    Every captured vehicle appearance is enhanced with <strong>4x Lanczos4 Super-Resolution + Bilateral De-blocking + CLAHE + Multi-Pass OCR + Multi-Frame Temporal Voting</strong>.
                  </div>
                </div>

                <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                  <button
                    onClick={() => setCapturesOnlyPlates(p => !p)}
                    style={{
                      padding: '6px 11px',
                      borderRadius: '6px',
                      fontSize: '11.5px',
                      fontWeight: 700,
                      cursor: 'pointer',
                      border: capturesOnlyPlates ? '1px solid #34d399' : '1px solid rgba(148, 163, 184, 0.35)',
                      background: capturesOnlyPlates ? 'rgba(6, 78, 59, 0.65)' : 'rgba(30, 41, 59, 0.85)',
                      color: capturesOnlyPlates ? '#6ee7b7' : '#cbd5e1',
                    }}
                  >
                    {capturesOnlyPlates ? '✓ Showing Decoded Plates Only' : 'Filter: Decoded Plates Only'}
                  </button>
                  <button
                    onClick={() => fetchCapturedFrames(selectedCaptureCam, captureSourceMode)}
                    style={{
                      padding: '6px 11px',
                      borderRadius: '6px',
                      fontSize: '11.5px',
                      cursor: 'pointer',
                      border: '1px solid rgba(56, 189, 248, 0.35)',
                      background: 'rgba(15, 23, 42, 0.9)',
                      color: '#38bdf8',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '5px',
                    }}
                  >
                    <RefreshCw size={12} /> Refresh
                  </button>
                </div>
              </div>

              {/* Camera Folder Selector Pills */}
              <div
                style={{
                  display: 'flex',
                  flexWrap: 'wrap',
                  gap: '5px',
                  maxHeight: '92px',
                  overflowY: 'auto',
                  padding: '4px',
                  background: 'rgba(9, 13, 22, 0.75)',
                  borderRadius: '6px',
                  border: '1px solid rgba(51, 65, 85, 0.6)',
                }}
              >
                <button
                  onClick={() => {
                    setSelectedCaptureCam('all')
                    fetchCapturedFrames('all', captureSourceMode)
                  }}
                  style={{
                    padding: '4px 9px',
                    borderRadius: '5px',
                    fontSize: '11px',
                    fontWeight: 700,
                    cursor: 'pointer',
                    border: selectedCaptureCam === 'all' ? '1px solid #38bdf8' : '1px solid rgba(71, 85, 105, 0.5)',
                    background: selectedCaptureCam === 'all' ? 'rgba(14, 116, 144, 0.5)' : 'rgba(15, 23, 42, 0.8)',
                    color: selectedCaptureCam === 'all' ? '#fff' : '#94a3b8',
                  }}
                >
                  ALL {capturedFolders.length} FOLDERS ({capturedFolders.reduce((s, f) => s + (f.total_captures || 0), 0)})
                </button>

                {capturedFolders.map(f => {
                  const active = selectedCaptureCam === f.camera_id
                  return (
                    <button
                      key={f.camera_id}
                      onClick={() => {
                        setSelectedCaptureCam(f.camera_id)
                        fetchCapturedFrames(f.camera_id, captureSourceMode)
                      }}
                      style={{
                        padding: '4px 8px',
                        borderRadius: '5px',
                        fontSize: '10.5px',
                        fontWeight: 600,
                        cursor: 'pointer',
                        border: active
                          ? '1px solid #34d399'
                          : f.total_captures > 0
                          ? '1px solid rgba(16, 185, 129, 0.35)'
                          : '1px solid rgba(51, 65, 85, 0.45)',
                        background: active
                          ? 'rgba(6, 78, 59, 0.75)'
                          : f.total_captures > 0
                          ? 'rgba(6, 78, 59, 0.25)'
                          : 'rgba(15, 23, 42, 0.6)',
                        color: active ? '#ecfdf5' : f.total_captures > 0 ? '#6ee7b7' : '#64748b',
                      }}
                      title={`${f.folder_path} — ${f.total_captures} captures (${f.decoded_plates} plates)`}
                    >
                      {f.camera_id.toUpperCase()} ({f.total_captures})
                    </button>
                  )
                })}
              </div>

              {/* Captured Vehicle & 4x Plate Strip Cards Grid */}
              <div
                style={{
                  maxHeight: '410px',
                  overflowY: 'auto',
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
                  gap: '10px',
                  paddingRight: '4px',
                }}
              >
                {capturedItems
                  .filter(item => (selectedCaptureCam === 'all' || item.camera_id === selectedCaptureCam) && (!capturesOnlyPlates || Boolean(item.plate_number)))
                  .map(item => (
                    <div
                      key={item.id}
                      style={{
                        background: item.is_threat ? 'rgba(127, 29, 29, 0.32)' : 'rgba(15, 23, 42, 0.85)',
                        border: item.is_threat
                          ? '1px solid #ef4444'
                          : item.plate_number
                          ? '1px solid rgba(16, 185, 129, 0.5)'
                          : '1px solid rgba(51, 65, 85, 0.7)',
                        borderRadius: '8px',
                        overflow: 'hidden',
                        display: 'flex',
                        flexDirection: 'column',
                      }}
                    >
                      <a href={item.image_url} target="_blank" rel="noreferrer" title="Click to open full forensic capture">
                        <img
                          src={item.image_url}
                          alt={item.filename}
                          style={{ width: '100%', height: '195px', objectFit: 'contain', background: '#090d16', display: 'block' }}
                        />
                      </a>
                      <div style={{ padding: '8px 10px', display: 'flex', flexDirection: 'column', gap: '5px' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span
                            style={{
                              fontSize: '10.5px',
                              fontWeight: 700,
                              color: '#38bdf8',
                              background: 'rgba(56, 189, 248, 0.14)',
                              padding: '1px 6px',
                              borderRadius: '4px',
                            }}
                          >
                            {item.camera_id.toUpperCase()}
                          </span>
                          <span style={{ fontSize: '10.5px', color: '#94a3b8' }}>
                            {item.vehicle_class} ({item.confidence}%)
                          </span>
                        </div>

                        {item.plate_number ? (
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                            <div className={`hsrp-plate-badge ${item.is_threat ? 'hsrp-threat' : ''}`}>
                              <span className="hsrp-ind">IND</span>
                              <span className="hsrp-num">{item.plate_number}</span>
                            </div>
                            {onSelectVehicle && (
                              <button
                                className="btn-side-track"
                                onClick={() => {
                                  setShowCapturesModal(false)
                                  onSelectVehicle({ plate: item.plate_number })
                                }}
                              >
                                <Navigation size={10} /> GIS
                              </button>
                            )}
                          </div>
                        ) : (
                          <div style={{ fontSize: '11px', color: '#64748b' }}>
                            Saved in <code>{item.camera_id}/</code> • 4x Plate Strip Ready
                          </div>
                        )}
                      </div>
                    </div>
                  ))}

                {capturedItems.filter(item => (selectedCaptureCam === 'all' || item.camera_id === selectedCaptureCam) && (!capturesOnlyPlates || Boolean(item.plate_number))).length === 0 && (
                  <div className="side-empty-box" style={{ gridColumn: '1 / -1', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '10px', padding: '24px' }}>
                    <div>
                      No captures yet in <code>{selectedCaptureCam === 'all' ? 'captured_vehicles/*' : `captured_vehicles/${selectedCaptureCam}`}</code>.
                      As vehicles appear on <strong>{selectedCaptureCam.toUpperCase()}</strong>, their best-shot frames &amp; 4x super-resolved plate crops are automatically saved into this camera's folder!
                    </div>
                    {selectedCaptureCam !== 'all' && (
                      <button
                        onClick={() => {
                          setShowCapturesModal(false)
                          openCameraInspector(selectedCaptureCam)
                        }}
                        style={{
                          padding: '6px 14px',
                          borderRadius: '6px',
                          background: 'rgba(14, 116, 144, 0.55)',
                          border: '1px solid #38bdf8',
                          color: '#f8fafc',
                          fontSize: '12px',
                          fontWeight: 700,
                          cursor: 'pointer',
                        }}
                      >
                        ▶ Open {selectedCaptureCam.toUpperCase()} Live Stream to Capture Vehicles
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Settings Modal */}
      {showSettingsModal && (
        <div className="modal-overlay" onClick={() => setShowSettingsModal(false)}>
          <div className="modal-card" onClick={e => e.stopPropagation()}>
            <div className="modal-header">
              <span className="modal-title">Camera Feed Source &amp; Groq Vision AI</span>
              <button className="btn-icon-ghost" onClick={() => setShowSettingsModal(false)}>
                <X size={16} />
              </button>
            </div>
            <div className="modal-tabs">
              {['groq', 'sentinel', 'webcam', 'custom'].map(t => (
                <button key={t} className={`modal-tab ${activeTab === t ? 'active' : ''}`} onClick={() => setActiveTab(t)}>
                  {t === 'groq' ? <><Sparkles size={12} /> Groq Vision AI</> :
                   t === 'sentinel' ? <><Globe size={12} /> Sentinel Grid</> :
                   t === 'webcam' ? <><Camera size={12} /> Webcam</> :
                   <><Radio size={12} /> Custom RTSP</>}
                </button>
              ))}
            </div>
            <div className="modal-body">
              {activeTab === 'groq' && (
                <div className="tab-pane">
                  <p className="tab-desc">
                    Groq LPU Vision (<code>qwen/qwen3.8-27b</code>) + LangGraph Agent (<code>openai/gpt-oss-120b</code>) reads low-quality, angled, and motion-blurred number plates on both Custom Video Feeds and Live Camera Feeds.
                  </p>
                  <div className="form-group">
                    <label>Groq API Key (<code>GROQ_API_KEY</code>)</label>
                    <input
                      type="text"
                      placeholder="gsk_..."
                      value={groqApiKey}
                      onChange={e => setGroqApiKey(e.target.value)}
                      className="form-input"
                    />
                  </div>
                  <button className="btn-modal-action" onClick={() => handleSaveSettings('sentinel')}>
                    <Check size={13} /> Save Groq Vision Key
                  </button>
                </div>
              )}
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
                  <p className="tab-desc">Stream from your local webcam. YOLOv8 + EasyOCR + Groq Vision will detect license plates in real time.</p>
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
                  onClick={handleToggleSingleFeedOnly}
                  style={{
                    borderColor: singleFeedOnly ? 'rgba(56, 189, 248, 0.85)' : undefined,
                    background: singleFeedOnly ? 'rgba(14, 116, 144, 0.65)' : undefined,
                    color: singleFeedOnly ? '#e0f2fe' : undefined,
                  }}
                  title="Run only this single camera feed and keep all other feeds stopped"
                >
                  <Maximize2 size={12} />
                  <span>{singleFeedOnly ? 'Single Feed: ON' : 'Single Feed Only'}</span>
                </button>
                <button
                  className="btn-stage-action"
                  onClick={allFeedsStopped ? handleResumeAllFeeds : handleStopAllFeeds}
                  style={{
                    borderColor: allFeedsStopped ? 'rgba(16, 185, 129, 0.7)' : 'rgba(239, 68, 68, 0.75)',
                    background: allFeedsStopped ? 'rgba(5, 150, 105, 0.65)' : 'rgba(220, 38, 38, 0.65)',
                    color: '#ffffff',
                  }}
                  title={allFeedsStopped ? 'Resume feed' : 'Stop all feeds (Custom Video & Live Camera)'}
                >
                  {allFeedsStopped ? <Play size={12} /> : <Pause size={12} />}
                  <span>{allFeedsStopped ? 'Resume Feeds' : 'Stop All Feeds'}</span>
                </button>
                <button
                  className="btn-stage-action"
                  onClick={() => {
                    fetchCustomFeeds()
                    setShowCustomVideosModal(true)
                  }}
                  title="Choose a project video file to run on this camera"
                >
                  <Play size={12} />
                  <span>{getCustomVideoUrlForCamera(inspectedCam.camera_id) ? 'Change Video' : 'Use Project Video'}</span>
                </button>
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
              {allFeedsStopped || !activeStreams.has(inspectedCam.camera_id) ? (
                <div
                  style={{
                    width: '100%',
                    height: '100%',
                    minHeight: '420px',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '14px',
                    background: 'radial-gradient(circle at center, rgba(15, 23, 42, 0.96), rgba(2, 6, 23, 0.99))',
                    color: '#e2e8f0',
                    textAlign: 'center',
                    padding: '24px',
                  }}
                >
                  <Pause size={44} style={{ color: '#f87171', opacity: 0.9 }} />
                  <div style={{ fontSize: '16px', fontWeight: 800, letterSpacing: '0.6px', color: '#f8fafc' }}>
                    ALL FEEDS STOPPED (LIVE & CUSTOM VIDEO)
                  </div>
                  <div style={{ fontSize: '12.5px', color: '#94a3b8', maxWidth: '460px' }}>
                    Streaming and AI vehicle/plate detection are currently paused for{' '}
                    <strong style={{ color: '#38bdf8' }}>{inspectedCam.camera_id.toUpperCase()}</strong> and all other feeds.
                  </div>
                  <div style={{ display: 'flex', gap: '10px', marginTop: '6px' }}>
                    <button
                      onClick={() => {
                        setSingleFeedOnly(true)
                        handleSelectSingleFeedCamera(inspectedCam.camera_id)
                      }}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '7px',
                        padding: '8px 16px',
                        borderRadius: '8px',
                        fontSize: '12.5px',
                        fontWeight: 700,
                        cursor: 'pointer',
                        border: '1px solid rgba(56, 189, 248, 0.7)',
                        background: 'linear-gradient(135deg, rgba(14, 116, 144, 0.85), rgba(3, 105, 161, 0.85))',
                        color: '#ffffff',
                      }}
                    >
                      <Play size={14} />
                      <span>Resume This Single Feed Only ({inspectedCam.camera_id.toUpperCase()})</span>
                    </button>
                    <button
                      onClick={handleResumeAllFeeds}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '7px',
                        padding: '8px 16px',
                        borderRadius: '8px',
                        fontSize: '12.5px',
                        fontWeight: 700,
                        cursor: 'pointer',
                        border: '1px solid rgba(16, 185, 129, 0.7)',
                        background: 'linear-gradient(135deg, rgba(5, 150, 105, 0.85), rgba(4, 120, 87, 0.85))',
                        color: '#ffffff',
                      }}
                    >
                      <Play size={14} />
                      <span>Resume Feeds</span>
                    </button>
                  </div>
                </div>
              ) : feedMode === 'hls' && inspectedCam.camera_id !== 'cam-live' && !getCustomVideoUrlForCamera(inspectedCam.camera_id) ? (
                <HlsPlayer
                  hlsUrl={`https://cctv.corp8.cloud/${inspectedCam.camera_id}/index.m3u8`}
                  className="cctv-feed-img"
                  fallbackSrc={`/api/cameras/${inspectedCam.camera_id}/live`}
                />
              ) : (
                <RealTimeAICanvasPlayer
                  cameraId={inspectedCam.camera_id}
                  cameraName={inspectedCam.name}
                  showAI={feedMode === 'ai'}
                  events={inspectedBackendEvents}
                  onRealTimeDetections={handleInspectorDetections}
                  customVideoSrc={getCustomVideoUrlForCamera(inspectedCam.camera_id)}
                  highResCapture={true}
                  watchlistSet={watchlistSet}
                  onAlertTriggered={onAlertTriggered}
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
                    <span className="side-fps-tag">720p YOLO+OCR</span>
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
                                    HSRP OCR: Scanning Plate ROI...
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
                      : 'Capturing real-time vehicle detections from the video stream...'}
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
          <div
            className={`video-grid ${
              singleFeedOnly
                ? 'video-grid--single'
                : pageSize === 6
                ? 'video-grid--3col'
                : 'video-grid--4col'
            }`}
          >
            {(singleFeedOnly
              ? cameras.filter(c => c.camera_id === (inspectedCamId || singleFeedCamId || displayCameras[0]?.camera_id))
              : displayCameras
            ).map(cam => {
              const events = cameraEvents[cam.camera_id] || []
              const isWebcam = cam.camera_id === 'cam-live'
              const isStreaming = !allFeedsStopped && activeStreams.has(cam.camera_id)
              const city = CAMERA_CITY[cam.camera_id] || cam.zone_id || ''
              const customSrc = getCustomVideoUrlForCamera(cam.camera_id)

              return (
                <div
                  key={cam.id || cam.camera_id}
                  className={`camera-card ${isStreaming ? 'streaming-live' : ''}`}
                >
                  {/* Card Header */}
                  <div className="cam-card-header" onClick={() => openCameraInspector(cam.camera_id)}>
                    <div className="cam-name-row">
                      <span className={`status-dot ${isStreaming ? 'dot-online' : 'dot-offline'}`} />
                      <span className="cam-name" title={cam.name}>{cam.name}</span>
                      {city && <span className="cam-city">{city}</span>}
                    </div>
                    <div className="cam-header-right">
                      {customSrc && (
                        <span className="badge-project-video">
                          PROJECT VIDEO
                        </span>
                      )}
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
                      {feedMode === 'hls' && !isWebcam && !customSrc ? (
                        <HlsPlayer
                          hlsUrl={`https://cctv.corp8.cloud/${cam.camera_id}/index.m3u8`}
                          className="cctv-feed-img"
                          fallbackSrc={`/api/cameras/${cam.camera_id}/live`}
                        />
                      ) : (
                        <RealTimeAICanvasPlayer
                          cameraId={cam.camera_id}
                          cameraName={cam.name}
                          showAI={feedMode === 'ai'}
                          events={events}
                          pauseDetection={Boolean(inspectedCamId)}
                          customVideoSrc={customSrc}
                          highResCapture={false}
                          watchlistSet={watchlistSet}
                          onAlertTriggered={onAlertTriggered}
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
                          {customSrc
                            ? 'PROJECT VIDEO • YOLOv8+OCR'
                            : feedMode === 'ai'
                            ? 'WEBRTC • YOLOv8 HUD'
                            : 'WEBRTC • 60 FPS RAW'}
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
                        <span className="plates-empty">Live YOLOv8 + Plate OCR active • Click to open ANPR side panel</span>
                        <ChevronRight size={12} className="text-muted" />
                      </div>
                    ) : (
                      <div className="plates-row">
                        {events.slice(0, 2).map((evt, i) => {
                          const vBadge = getVehicleBadge(evt.vehicle_type)
                          const normEvtP = String(evt.plate_number || '').replace(/[^A-Z0-9]/g, '').toUpperCase()
                          const isEvtThreat = Boolean(evt.is_threat || (normEvtP && watchlistSet.has(normEvtP)))
                          return (
                            <button
                              key={evt.event_id || i}
                              className={`plate-chip ${isEvtThreat ? 'plate-threat' : ''}`}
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
                              {isEvtThreat && <ShieldAlert size={9} />}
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
