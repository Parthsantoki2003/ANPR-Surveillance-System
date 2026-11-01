import React, { useState, useEffect, useRef } from 'react'
import {
  Video, Radio, Car, ChevronDown, ChevronUp, ChevronLeft, ChevronRight,
  Navigation, Search, ShieldAlert, Gauge,
  RefreshCw, Settings, Camera, Globe, Clock3, Key,
  Check, X, Play, Pause, Square, Eye, EyeOff, Download,
  Cpu, Sparkles, Maximize2, Minimize2, ArrowLeft, Activity, ScanLine
} from 'lucide-react'
import { inferCaptureCountry } from '../utils/captureCountry'

// Vite exposes only VITE_-prefixed root .env values to this UI. Keep the grid
// admission cap at the backend's six detector slots; OCR uploads use a separate pool.
const boundedInt = (value, fallback, low, high) => {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? Math.max(low, Math.min(high, Math.round(parsed))) : fallback
}
const boundedFloat = (value, fallback, low, high) => {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? Math.max(low, Math.min(high, parsed)) : fallback
}
const GRID_DETECT_MAX_IN_FLIGHT = boundedInt(
  import.meta.env.VITE_ANPR_GRID_MAX_IN_FLIGHT, 8, 1, 8
)
const INSPECTOR_DETECT_INTERVAL_MS = boundedInt(
  import.meta.env.VITE_ANPR_INSPECTOR_DETECT_INTERVAL_MS, 80, 50, 250
)
const CUSTOM_DETECT_INTERVAL_MS = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_DETECT_INTERVAL_MS, 100, 50, 250
)
const CUSTOM_DETECT_WIDTH = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_DETECT_WIDTH, 960, 960, 1920
)
const GRID_FAST_DELAY_MS = boundedInt(import.meta.env.VITE_ANPR_GRID_FAST_DELAY_MS, 58, 20, 250)
const GRID_IDLE_DELAY_MS = boundedInt(import.meta.env.VITE_ANPR_GRID_IDLE_DELAY_MS, 95, 40, 500)
const GRID_FAST_MOTION_THRESHOLD = boundedFloat(
  import.meta.env.VITE_ANPR_GRID_FAST_MOTION_THRESHOLD, 0.012, 0.001, 0.2
)
const GRID_OCR_HIT_RESET_MS = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_HIT_RESET_MS, 5000, 500, 15000
)
const GRID_OCR_REQUIRED_HITS = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_REQUIRED_HITS, 2, 1, 5
)
const GRID_OCR_MIN_CONFIDENCE = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_MIN_CONFIDENCE, 15, 0, 100
)
const GRID_OCR_MIN_VEHICLE_WIDTH = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_MIN_VEHICLE_WIDTH, 32, 16, 300
)
const GRID_OCR_MIN_VEHICLE_HEIGHT = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_MIN_VEHICLE_HEIGHT, 20, 12, 200
)
const GRID_OCR_FAST_SINGLE_HIT_CONFIDENCE = boundedInt(
  import.meta.env.VITE_ANPR_GRID_FAST_SINGLE_HIT_CONFIDENCE, 75, 15, 100
)
const GRID_OCR_FAST_SINGLE_HIT_WIDTH = boundedInt(
  import.meta.env.VITE_ANPR_GRID_FAST_SINGLE_HIT_WIDTH, 64, 24, 500
)
const GRID_OCR_FAST_SINGLE_HIT_HEIGHT = boundedInt(
  import.meta.env.VITE_ANPR_GRID_FAST_SINGLE_HIT_HEIGHT, 32, 16, 300
)
const GRID_OCR_CAPTURE_BUDGET = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_CAPTURE_BUDGET, 10, 1, 30
)
const GRID_OCR_MAX_SUBMITS_PER_TRACK = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_MAX_SUBMITS_PER_TRACK, 8, 1, 15
)
const GRID_OCR_SOURCE_WIDTH = boundedInt(
  import.meta.env.VITE_ANPR_GRID_OCR_SOURCE_WIDTH, 960, 480, 1920
)
const CUSTOM_OCR_REQUIRED_HITS = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_REQUIRED_HITS, 1, 1, 10
)
const CUSTOM_OCR_MIN_CONFIDENCE = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_MIN_CONFIDENCE, 0, 0, 100
)
const CUSTOM_OCR_MIN_VEHICLE_WIDTH = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_MIN_VEHICLE_WIDTH, 16, 16, 300
)
const CUSTOM_OCR_MIN_VEHICLE_HEIGHT = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_MIN_VEHICLE_HEIGHT, 12, 12, 200
)
const CUSTOM_OCR_CAPTURE_BUDGET = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_CAPTURE_BUDGET, 8, 1, 30
)
const CUSTOM_OCR_MAX_SUBMITS_PER_TRACK = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_MAX_SUBMITS_PER_TRACK, 8, 1, 15
)
const CUSTOM_OCR_FAST_SINGLE_HIT_CONFIDENCE = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_FAST_SINGLE_HIT_CONFIDENCE, 75, 15, 100
)
const CUSTOM_OCR_FAST_SINGLE_HIT_WIDTH = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_FAST_SINGLE_HIT_WIDTH, 48, 24, 500
)
const CUSTOM_OCR_FAST_SINGLE_HIT_HEIGHT = boundedInt(
  import.meta.env.VITE_ANPR_CUSTOM_OCR_FAST_SINGLE_HIT_HEIGHT, 24, 12, 200
)
let gridDetectRequestsInFlight = 0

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
    return { style: 'SEDAN', type: 'sedan', color: '#818cf8' }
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
  paused = false,
  customVideoSrc = '',
  highResCapture = false,
  processingProfile = 'inspector',
  watchlistSet = null,
  onAlertTriggered = null,
}) {
  const videoRef = useRef(null)
  const imgRef = useRef(null)
  const canvasRef = useRef(null)
  const offscreenRef = useRef(null)
  const ocrFrameCanvasRef = useRef(null)
  const ocrTrackLastSubmitRef = useRef(new Map())
  const ocrCaptureBudgetRef = useRef({ windowStart: 0, used: 0 })
  const frameSequenceRef = useRef(0)
  const cropCanvasRef = useRef(null)
  const plateCropCanvasRef = useRef(null)
  const tracksRef = useRef([])
  const trackMotionRef = useRef(new Map())
  const targetTracksRef = useRef([])
  const detectInFlightRef = useRef(false)
  const abortControllerRef = useRef(null)
  const onDetectionsRef = useRef(onRealTimeDetections)
  onDetectionsRef.current = onRealTimeDetections
  const onAlertRef = useRef(onAlertTriggered)
  onAlertRef.current = onAlertTriggered
  const watchlistSetRef = useRef(watchlistSet)
  watchlistSetRef.current = watchlistSet
  const pausedRef = useRef(paused)
  pausedRef.current = paused
  const pauseDetectionRef = useRef(pauseDetection)
  pauseDetectionRef.current = pauseDetection
  const lastAlertNotifyRef = useRef(0)
  const lastCropTimeRef = useRef(0)
  const whepFailCountRef = useRef(0)

  const isWebcam = cameraId === 'cam-live'
  // Always try live WebRTC WHEP first; never fall back to local/custom MP4 files for live cameras
  const [useMjpegFallback, setUseMjpegFallback] = useState(false)
  const [streamStatus, setStreamStatus] = useState(
    paused
      ? 'FEED PAUSED'
      : customVideoSrc
      ? 'LOADING PROJECT VIDEO...'
      : 'CONNECTING LIVE WEBRTC...'
  )

  // Reset MJPEG fallback when camera or customVideoSrc changes
  useEffect(() => {
    setUseMjpegFallback(false)
    trackMotionRef.current.clear()
    tracksRef.current = []
  }, [cameraId, customVideoSrc, isWebcam])

  // Synchronize HTML5 <video> element and WebRTC tracks with `paused` state so pausing genuinely halts everything
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    if (paused) {
      tracksRef.current = []
      if (abortControllerRef.current) {
        try {
          abortControllerRef.current.abort()
        } catch {}
        abortControllerRef.current = null
      }
      try {
        video.pause()
        if (video.srcObject && typeof video.srcObject.getTracks === 'function') {
          video.srcObject.getTracks().forEach((t) => {
            t.enabled = false
            try { t.stop() } catch {}
          })
        }
        video.srcObject = null
        if (video.src) {
          video.removeAttribute('src')
          video.load()
        }
      } catch {}
      setStreamStatus('FEED PAUSED')
    }
  }, [paused])

  // 1. Connect the camera <video> through authenticated WHEP/WebRTC or the RTSP-backed MJPEG fallback.
  useEffect(() => {
    const video = videoRef.current
    if (!video) return

    // If paused, completely halt all network streams and WebRTC connections
    if (paused) {
      try {
        video.pause()
        if (video.srcObject && typeof video.srcObject.getTracks === 'function') {
          video.srcObject.getTracks().forEach((t) => {
            try { t.stop() } catch {}
          })
        }
        video.srcObject = null
        if (video.src) {
          video.removeAttribute('src')
          video.load()
        }
      } catch {}
      setStreamStatus('FEED PAUSED')
      return
    }

    // CASE A: Custom Project Video Feed (explicitly selected by user)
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
        if (!pausedRef.current) {
          video.play().catch(() => {})
        } else {
          video.pause()
        }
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
    let hlsInstance = null
    let localStream = null
    let cancelled = false
    let retryTimer = null
    let connectTimeoutTimer = null

    // Live recovery retries authenticated WebRTC, then falls back to the backend RTSP stream.
    const fallbackToRtspOrRetry = () => {
      if (cancelled || pausedRef.current || !videoRef.current) return
      try {
        if (pc) {
          try { pc.close() } catch {}
          pc = null
        }
        const v = videoRef.current
        if (v && v.srcObject) {
          try {
            if (typeof v.srcObject.getTracks === 'function') {
              v.srcObject.getTracks().forEach((t) => t.stop())
            }
          } catch {}
          v.srcObject = null
        }
        if (!cancelled && !pausedRef.current) {
          whepFailCountRef.current += 1
          if (whepFailCountRef.current >= 2) {
            setUseMjpegFallback(true)
            setStreamStatus('REAL LIVE RTSP • SENTINEL GRID')
            retryTimer = setTimeout(() => {
              if (!cancelled && !pausedRef.current) {
                whepFailCountRef.current = 0
                setUseMjpegFallback(false)
                startWebRTC()
              }
            }, 60000)
          } else {
            setStreamStatus('RECONNECTING LIVE WEBRTC...')
            retryTimer = setTimeout(() => {
              if (!cancelled && !pausedRef.current) startWebRTC()
            }, 3000)
          }
        }
      } catch {}
    }

    const startWebRTC = async () => {
      if (cancelled || pausedRef.current) return

      if (isWebcam && navigator.mediaDevices?.getUserMedia) {
        try {
          const s = await navigator.mediaDevices.getUserMedia({
            video: { width: 1280, height: 720, frameRate: 30 },
            audio: false,
          })
          if (cancelled || pausedRef.current) {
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
          // Fall through to live stream if no local webcam
        }
      }

      // Safety timeout: only clear once actual video frames (videoWidth > 0) are decoded!
      // In WebRTC, pc.ontrack fires synchronously during setRemoteDescription BEFORE any RTP frame arrives.
      if (connectTimeoutTimer) clearTimeout(connectTimeoutTimer)
      connectTimeoutTimer = setTimeout(() => {
        if (!cancelled && !pausedRef.current) {
          const hasDecodedFrame = Boolean(videoRef.current && videoRef.current.videoWidth > 0 && !videoRef.current.paused)
          if (!hasDecodedFrame) {
            fallbackToRtspOrRetry()
          }
        }
      }, 7500)

      try {
        setStreamStatus('CONNECTING LIVE WEBRTC...')
        pc = new RTCPeerConnection({
          iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
        })

        pc.addTransceiver('video', { direction: 'recvonly' })

        pc.ontrack = (event) => {
          if (cancelled || pausedRef.current || !videoRef.current) return
          const v = videoRef.current
          if (event.streams && event.streams[0]) {
            v.srcObject = event.streams[0]
          } else {
            const inbound = new MediaStream([event.track])
            v.srcObject = inbound
          }
          v.muted = true
          v.playsInline = true
          v.onloadeddata = () => {
            if (v.videoWidth > 0 && connectTimeoutTimer) {
              clearTimeout(connectTimeoutTimer)
              connectTimeoutTimer = null
              whepFailCountRef.current = 0
              setStreamStatus('LIVE WEBRTC • 60 FPS')
            }
          }
          if (!pausedRef.current) {
            v.play().catch(() => {})
          }
        }

        pc.onconnectionstatechange = () => {
          if (cancelled || pausedRef.current || !pc) return
          if (pc.connectionState === 'connected' && videoRef.current?.videoWidth > 0) {
            if (connectTimeoutTimer) clearTimeout(connectTimeoutTimer)
            setStreamStatus('LIVE WEBRTC • 60 FPS')
          } else if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
            fallbackToRtspOrRetry()
          }
        }

        const offer = await pc.createOffer()
        await pc.setLocalDescription(offer)

        // Wait briefly for ICE candidates (max 350ms)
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
            }, 350)
          })
        }

        if (cancelled || pausedRef.current || !pc || !pc.localDescription) return

        const targetCam = isWebcam ? 'cam01' : cameraId
        if (!window.__whepSem) {
          window.__whepSem = { active: 0, queue: [] }
        }
        const sem = window.__whepSem
        if (sem.active >= 10) {
          await new Promise((r) => sem.queue.push(r))
        }
        sem.active += 1
        let res
        try {
          res = await fetch(`/api/cameras/${targetCam}/whep`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/sdp' },
            body: pc.localDescription.sdp,
          })
        } finally {
          sem.active = Math.max(0, sem.active - 1)
          if (sem.queue.length > 0) {
            const next = sem.queue.shift()
            if (next) next()
          }
        }

        if (!res.ok) {
          throw new Error(`WHEP HTTP ${res.status}`)
        }

        const answerSdp = await res.text()
        if (!cancelled && !pausedRef.current && pc) {
          await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp })
        }
      } catch (err) {
        if (!cancelled && !pausedRef.current) {
          fallbackToRtspOrRetry()
        }
      }
    }

    startWebRTC()

    return () => {
      cancelled = true
      if (connectTimeoutTimer) clearTimeout(connectTimeoutTimer)
      if (retryTimer) clearTimeout(retryTimer)
      if (hlsInstance) {
        try { hlsInstance.destroy() } catch {}
        hlsInstance = null
      }
      if (pc) {
        try { pc.close() } catch {}
      }
      if (localStream) {
        localStream.getTracks().forEach((t) => t.stop())
      }
    }
  }, [cameraId, isWebcam, useMjpegFallback, customVideoSrc, paused])

  // 2. Real-Time CUDA YOLOv8 Vehicle + License Plate Detection & EasyOCR Loop
  useEffect(() => {
    if (paused || pauseDetection) {
      trackMotionRef.current.clear()
      tracksRef.current = []
      if (abortControllerRef.current) {
        try {
          abortControllerRef.current.abort()
        } catch {}
        abortControllerRef.current = null
      }
      detectInFlightRef.current = false
      return
    }

    let cancelled = false
    let nextTimer = null
    detectInFlightRef.current = false
    const isGridProfile = processingProfile === 'grid'
    const isCustomFeed = Boolean(customVideoSrc)
    const isHdPass = !isGridProfile && Boolean(highResCapture || customVideoSrc)
    const capW = isGridProfile ? 480 : isCustomFeed ? CUSTOM_DETECT_WIDTH : isHdPass ? 960 : 640
    const capH = isGridProfile ? 270 : Math.round(capW * 9 / 16)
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
      if (cancelled || paused || pauseDetection) return
      if (nextTimer) clearTimeout(nextTimer)
      nextTimer = setTimeout(runYoloPass, delayMs)
    }

    const detectionDelay = () => {
      if (!isGridProfile) {
        return isCustomFeed ? CUSTOM_DETECT_INTERVAL_MS : INSPECTOR_DETECT_INTERVAL_MS
      }
      // Let a camera containing a direction-stable fast vehicle receive its
      // next observation first. Empty or slow scenes keep the lighter cadence.
      const hasFastVehicle = tracksRef.current.some((track) =>
        track.motion_stable && Number(track.motion_speed || 0) >= GRID_FAST_MOTION_THRESHOLD
      )
      return hasFastVehicle ? GRID_FAST_DELAY_MS : GRID_IDLE_DELAY_MS
    }

    const runYoloPass = () => {
      if (cancelled || paused || pauseDetection) return
      if (detectInFlightRef.current) {
        scheduleNextPass(detectionDelay())
        return
      }
      if (isGridProfile && gridDetectRequestsInFlight >= GRID_DETECT_MAX_IN_FLIGHT) {
        scheduleNextPass(detectionDelay())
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
        if (sourceEl.paused || sourceEl.ended || sourceEl.readyState < 2 || sourceEl.videoWidth === 0) {
          scheduleNextPass(120)
          return
        }
      }

      // Fast detection canvas: 960x540 for Expanded Inspector (so background ANPR gets sharp vehicle crops)
      // and 640x360 for grid tiles (zero CPU/network lag while liveInspectorVehicles still crops directly from native HD sourceEl)
      const nativeW = isImgMode ? (sourceEl.naturalWidth || capW) : (sourceEl.videoWidth || capW)
      const nativeH = isImgMode ? (sourceEl.naturalHeight || capH) : (sourceEl.videoHeight || capH)
      const targetCapW = isGridProfile ? 640 : isCustomFeed ? CUSTOM_DETECT_WIDTH : isHdPass ? 960 : 640
      const targetCapH = Math.round(targetCapW * (nativeH / Math.max(1, nativeW)))
      if (offCanvas.width !== targetCapW || offCanvas.height !== targetCapH) {
        offCanvas.width = targetCapW
        offCanvas.height = targetCapH
        if (offCtx) {
          offCtx.imageSmoothingEnabled = true
          offCtx.imageSmoothingQuality = 'high'
        }
      }

      detectInFlightRef.current = true
      let hasGridSlot = isGridProfile
      if (hasGridSlot) gridDetectRequestsInFlight += 1
      const releaseGridSlot = () => {
        if (!hasGridSlot) return
        hasGridSlot = false
        gridDetectRequestsInFlight = Math.max(0, gridDetectRequestsInFlight - 1)
      }
      try {
        // Keep a higher-detail copy of this exact frame for OCR crops. The detector
        // request remains small so inference and frame sampling stay responsive.
        const ocrFrame = ocrFrameCanvasRef.current || document.createElement('canvas')
        const ocrW = isGridProfile
          ? Math.min(GRID_OCR_SOURCE_WIDTH, nativeW)
          : Math.min(1920, nativeW)
        const ocrH = Math.round(ocrW * (nativeH / Math.max(1, nativeW)))
        if (ocrFrame.width !== ocrW || ocrFrame.height !== ocrH) {
          ocrFrame.width = ocrW
          ocrFrame.height = ocrH
        }
        ocrFrameCanvasRef.current = ocrFrame
        ocrFrame.getContext('2d')?.drawImage(sourceEl, 0, 0, ocrW, ocrH)
        const frameId = `${Date.now()}-${++frameSequenceRef.current}`
        const frameCapturedAt = performance.now()
        offCtx.drawImage(sourceEl, 0, 0, offCanvas.width, offCanvas.height)
        offCanvas.toBlob(
          async (blob) => {
            if (!blob || cancelled || paused || pauseDetection) {
              releaseGridSlot()
              detectInFlightRef.current = false
              return
            }
            const abortCtrl = new AbortController()
            abortControllerRef.current = abortCtrl
            try {
              const targetCam = isWebcam ? 'cam-live' : cameraId
              const srcMode = customVideoSrc ? 'custom' : 'live'
              const resp = await fetch(`/api/cameras/${targetCam}/detect?source=${srcMode}&ocr=false`, {
                method: 'POST',
                headers: { 'Content-Type': 'image/jpeg' },
                body: blob,
                signal: abortCtrl.signal,
              })
              if (resp.ok && !cancelled && !paused && !pauseDetection) {
                const data = await resp.json()
                if (!cancelled && Array.isArray(data.tracks)) {
                  const cw = 640
                  const ch = 360
                  const responseReceivedAt = performance.now()
                  const responseDelayMs = Math.max(0, responseReceivedAt - frameCapturedAt)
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

                    const stableMotion = t.motion_stable !== false
                    const rawVx = Number(t.vx || 0) * cw
                    const rawVy = Number(t.vy || 0) * ch
                    const boxWidth = (t.x2 - t.x1) * cw
                    const detectedBoxHeight = (t.y2 - t.y1) * ch
                    const centerX = (t.x1 + t.x2) * 0.5
                    const centerY = (t.y1 + t.y2) * 0.5
                    const previousMotion = t.track_id != null
                      ? trackMotionRef.current.get(t.track_id)
                      : null
                    const sampleAgeMs = previousMotion
                      ? frameCapturedAt - previousMotion.capturedAt
                      : 0
                    let velocityX = 0
                    let velocityY = 0
                    if (
                      stableMotion
                      && previousMotion
                      && sampleAgeMs >= 40
                      && sampleAgeMs <= 2000
                    ) {
                      const measuredX = (centerX - previousMotion.centerX) * cw * 1000 / sampleAgeMs
                      const measuredY = (centerY - previousMotion.centerY) * ch * 1000 / sampleAgeMs
                      velocityX = Math.max(-900, Math.min(900, previousMotion.velocityX * 0.4 + measuredX * 0.6))
                      velocityY = Math.max(-900, Math.min(900, previousMotion.velocityY * 0.4 + measuredY * 0.6))
                    }
                    if (t.track_id != null) {
                      trackMotionRef.current.set(t.track_id, {
                        centerX, centerY, capturedAt: frameCapturedAt, velocityX, velocityY,
                      })
                      if (trackMotionRef.current.size > 256) {
                        for (const [id, motion] of trackMotionRef.current) {
                          if (frameCapturedAt - motion.capturedAt > 5000) trackMotionRef.current.delete(id)
                        }
                      }
                    }
                    const tx1 = Math.max(0, Math.min(cw - boxWidth, t.x1 * cw))
                    const ty1 = Math.max(0, Math.min(ch - detectedBoxHeight, t.y1 * ch))
                    const detectedPlateBottom = Array.isArray(t.plate_bbox) && t.plate_bbox.length === 4
                      ? Number(t.plate_bbox[3]) * ch
                      : 0
                    const ty2 = Math.min(
                      ch,
                      Math.max(ty1 + detectedBoxHeight, detectedPlateBottom + 4)
                    )

                    return {
                      track_id: t.track_id || null,
                      tentative: Boolean(t.tentative),
                      tx1,
                      ty1,
                      tx2: tx1 + boxWidth,
                      ty2,
                      vx: Math.max(-120, Math.min(120, rawVx * 0.35)),
                      vy: Math.max(-96, Math.min(96, rawVy * 0.35)),
                      velocityX,
                      velocityY,
                      targetAt: responseReceivedAt,
                      motion_speed: Number(t.motion_speed || 0),
                      motion_stable: stableMotion,
                      norm_x1: t.x1,
                      norm_y1: t.y1,
                      norm_x2: t.x2,
                      norm_y2: t.y2,
                      plate_bbox: t.plate_bbox || null,
                      plate_rel: plateRel,
                      style: t.style || 'SEDAN',
                      vehicle_type: t.vehicle_type || 'car',
                      conf: t.conf || 88,
                      color: t.color || '#818cf8',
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

                  const srcW = isImgMode ? (sourceEl.naturalWidth || offCanvas.width) : (sourceEl.videoWidth || offCanvas.width)
                  const srcH = isImgMode ? (sourceEl.naturalHeight || offCanvas.height) : (sourceEl.videoHeight || offCanvas.height)

                  // Queue sharp per-vehicle crops from the same source frame used for
                  // detection. This avoids blurring plates by resizing the entire feed.
                  const ocrSource = ocrFrameCanvasRef.current
                  if (ocrSource && ocrSource.width > 0 && ocrSource.height > 0) {
                    const cropSource = isCustomFeed ? sourceEl : ocrSource
                    const cropSourceWidth = isCustomFeed ? srcW : ocrSource.width
                    const cropSourceHeight = isCustomFeed ? srcH : ocrSource.height
                    const nowForOcr = Date.now()
                    const captureBudget = ocrCaptureBudgetRef.current
                    if (nowForOcr - captureBudget.windowStart >= 1000) {
                      captureBudget.windowStart = nowForOcr
                      captureBudget.used = 0
                    }
                    const ocrCandidates = isCustomFeed ? detected.slice(0, 8) : detected
                    for (const det of ocrCandidates) {
                      if (det.track_id == null || det.plate_text) continue
                      const trackKey = String(det.track_id)
                      const trackState = ocrTrackLastSubmitRef.current.get(trackKey) || {
                        hits: 0, lastSeen: 0, lastSent: 0, pending: false, submitted: false,
                      }
                      const hitResetMs = isGridProfile ? GRID_OCR_HIT_RESET_MS : 1200
                      if (nowForOcr - trackState.lastSeen > hitResetMs) trackState.hits = 0
                      trackState.hits += 1
                      trackState.lastSeen = nowForOcr
                      ocrTrackLastSubmitRef.current.set(trackKey, trackState)

                      // The 30-camera grid samples each source less often, so two
                      // observed hits are enough to request one bounded best crop.
                      const vehicleW = (det.norm_x2 - det.norm_x1) * cropSourceWidth
                      const vehicleH = (det.norm_y2 - det.norm_y1) * cropSourceHeight
                      const fastStableTrack = (
                        det.motion_stable
                        && det.motion_speed >= GRID_FAST_MOTION_THRESHOLD
                      )
                      const singleFrameCandidate = Boolean(
                        isGridProfile
                        && (det.tentative || fastStableTrack)
                        && (det.conf || 0) >= GRID_OCR_FAST_SINGLE_HIT_CONFIDENCE
                        && vehicleW >= GRID_OCR_FAST_SINGLE_HIT_WIDTH
                        && vehicleH >= GRID_OCR_FAST_SINGLE_HIT_HEIGHT
                      )
                      const customQuickCapture = Boolean(
                        isCustomFeed
                        && (det.tentative || fastStableTrack)
                        && (det.conf || 0) >= CUSTOM_OCR_FAST_SINGLE_HIT_CONFIDENCE
                        && vehicleW >= CUSTOM_OCR_FAST_SINGLE_HIT_WIDTH
                        && vehicleH >= CUSTOM_OCR_FAST_SINGLE_HIT_HEIGHT
                      )
                      const requiredHits = isCustomFeed
                        ? customQuickCapture ? 1 : CUSTOM_OCR_REQUIRED_HITS
                        : isGridProfile
                          ? singleFrameCandidate ? 1 : GRID_OCR_REQUIRED_HITS
                          : fastStableTrack ? 2 : 4
                      const minimumConfidence = isGridProfile
                        ? singleFrameCandidate
                          ? GRID_OCR_FAST_SINGLE_HIT_CONFIDENCE
                          : GRID_OCR_MIN_CONFIDENCE
                        : isCustomFeed ? CUSTOM_OCR_MIN_CONFIDENCE : fastStableTrack ? 60 : 55
                      const minimumVehicleWidth = isGridProfile
                        ? singleFrameCandidate
                          ? GRID_OCR_FAST_SINGLE_HIT_WIDTH
                          : GRID_OCR_MIN_VEHICLE_WIDTH
                        : isCustomFeed ? CUSTOM_OCR_MIN_VEHICLE_WIDTH : fastStableTrack ? 104 : 88
                      const minimumVehicleHeight = isGridProfile
                        ? singleFrameCandidate
                          ? GRID_OCR_FAST_SINGLE_HIT_HEIGHT
                          : GRID_OCR_MIN_VEHICLE_HEIGHT
                        : isCustomFeed ? CUSTOM_OCR_MIN_VEHICLE_HEIGHT : 48
                      if (
                        trackState.hits < requiredHits
                        || (det.conf || 0) < minimumConfidence
                        || vehicleW < minimumVehicleWidth
                        || vehicleH < minimumVehicleHeight
                      ) continue
                      // Bound expensive OCR uploads separately from frame detection;
                      // space out submissions across the vehicle's approach trajectory so
                      // close-up sweet-spot frames are always captured.
                      const maxTrackSubmits = isCustomFeed
                        ? Math.max(CUSTOM_OCR_MAX_SUBMITS_PER_TRACK, 10)
                        : isGridProfile ? GRID_OCR_MAX_SUBMITS_PER_TRACK : 4
                      const captureBudgetLimit = isCustomFeed
                        ? CUSTOM_OCR_CAPTURE_BUDGET
                        : isGridProfile ? GRID_OCR_CAPTURE_BUDGET : 6
                      const currentVehicleArea = vehicleW * vehicleH
                      const priorBestArea = trackState.bestArea || 0
                      const priorSubmits = trackState.submitCount || 0
                      const normW = det.norm_x2 - det.norm_x1
                      const isDistantHorizon = normW < 0.058 && det.norm_y2 < 0.48
                      const isSweetSpot = det.norm_y2 >= 0.54 && det.norm_y2 <= 0.965 && normW >= 0.075
                      const isBottomClipped = det.norm_y2 >= 0.985 && priorSubmits >= 1
                      const hasGrownSignificantly = currentVehicleArea >= priorBestArea * 1.45
                      const sweetSpotRetryReady = isSweetSpot && (nowForOcr - (trackState.lastSent || 0) >= 500)
                      if (
                        trackState.pending
                        || isDistantHorizon
                        || priorSubmits >= maxTrackSubmits
                        || captureBudget.used >= captureBudgetLimit
                        || isBottomClipped
                        || (priorSubmits >= 1 && !hasGrownSignificantly && !sweetSpotRetryReady)
                      ) continue
                      const baseX = Math.max(0, Math.floor(det.norm_x1 * cropSourceWidth))
                      const baseY = Math.max(0, Math.floor(det.norm_y1 * cropSourceHeight))
                      const baseW = Math.max(1, Math.min(
                        cropSourceWidth - baseX,
                        Math.ceil((det.norm_x2 - det.norm_x1) * cropSourceWidth),
                      ))
                      const baseH = Math.max(1, Math.min(
                        cropSourceHeight - baseY,
                        Math.ceil((det.norm_y2 - det.norm_y1) * cropSourceHeight),
                      ))
                      const padX = isCustomFeed ? 0 : Math.max(10, Math.round(baseW * 0.14))
                      const padY = isCustomFeed ? 0 : Math.max(8, Math.round(baseH * 0.14))
                      const sx = Math.max(0, baseX - padX)
                      const sy = Math.max(0, baseY - padY)
                      const sw = Math.min(cropSourceWidth - sx, baseW + 2 * padX)
                      const sh = Math.min(cropSourceHeight - sy, baseH + 2 * padY)
                      if (sw < (isCustomFeed ? 16 : 48) || sh < (isCustomFeed ? 14 : 28)) continue

                      // Keep the native crop detail for plate characters; do not upscale or shrink source crops.
                      const scale = Math.min(1, (isCustomFeed ? 1920 : 1280) / Math.max(sw, sh))
                      const cropCanvas = document.createElement('canvas')
                      cropCanvas.width = Math.max(1, Math.round(sw * scale))
                      cropCanvas.height = Math.max(1, Math.round(sh * scale))
                      cropCanvas.getContext('2d')?.drawImage(
                        cropSource, sx, sy, sw, sh, 0, 0, cropCanvas.width, cropCanvas.height
                      )
                      if (ocrTrackLastSubmitRef.current.size > 256) {
                        for (const [key, state] of ocrTrackLastSubmitRef.current) {
                          if (nowForOcr - state.lastSeen > 8000) ocrTrackLastSubmitRef.current.delete(key)
                        }
                      }
                      // Reuse the exact native-frame plate ROI used by the visible vehicle card.
                      let psx, psy, psw, psh
                      if (det.plate_bbox && det.plate_bbox.length === 4) {
                        const [pbx1, pby1, pbx2, pby2] = det.plate_bbox
                        psx = Math.max(0, Math.floor(pbx1 * cropSourceWidth) - 4)
                        psy = Math.max(0, Math.floor(pby1 * cropSourceHeight) - 3)
                        psw = Math.max(16, Math.min(cropSourceWidth - psx, Math.ceil((pbx2 - pbx1) * cropSourceWidth) + 8))
                        psh = Math.max(10, Math.min(cropSourceHeight - psy, Math.ceil((pby2 - pby1) * cropSourceHeight) + 6))
                      } else {
                        const roiX = isCustomFeed ? baseX : sx
                        const roiY = isCustomFeed ? baseY : sy
                        const roiW = isCustomFeed ? baseW : sw
                        const roiH = isCustomFeed ? baseH : sh
                        psx = Math.max(0, Math.floor(roiX + roiW * 0.14))
                        psy = Math.max(0, Math.floor(roiY + roiH * 0.52))
                        psw = Math.max(16, Math.min(cropSourceWidth - psx, Math.ceil(roiW * 0.72)))
                        psh = Math.max(10, Math.min(cropSourceHeight - psy, Math.ceil(roiH * 0.42)))
                      }
                      if (!isGridProfile && !isCustomFeed && (psw < 56 || psh < 18)) continue
                      const plateScale = Math.min(
                        1, (isCustomFeed ? 1920 : 1280) / Math.max(psw, psh)
                      )
                      const plateCanvas = document.createElement('canvas')
                      plateCanvas.width = Math.max(1, Math.round(psw * plateScale))
                      plateCanvas.height = Math.max(1, Math.round(psh * plateScale))
                      plateCanvas.getContext('2d')?.drawImage(
                        cropSource, psx, psy, psw, psh, 0, 0, plateCanvas.width, plateCanvas.height
                      )

                      trackState.pending = true
                      captureBudget.used += 1
                      ocrTrackLastSubmitRef.current.set(trackKey, trackState)
                      const finishCapture = (accepted) => {
                        trackState.pending = false
                        if (accepted) {
                          trackState.submitCount = (trackState.submitCount || 0) + 1
                          trackState.lastSent = Date.now()
                          trackState.bestArea = Math.max(trackState.bestArea || 0, currentVehicleArea)
                        }
                        ocrTrackLastSubmitRef.current.set(trackKey, trackState)
                      }
                      cropCanvas.toBlob((vehicleBlob) => {
                        if (!vehicleBlob || cancelled) {
                          finishCapture(false)
                          return
                        }
                        plateCanvas.toBlob((plateBlob) => {
                          if (!plateBlob || cancelled) {
                            finishCapture(false)
                            return
                          }
                          const params = new URLSearchParams({
                            track_id: trackKey,
                            frame_id: frameId,
                            vehicle_type: det.vehicle_type || 'car',
                            display_style: det.style || 'CAR',
                            confidence: String((det.conf || 0) / 100),
                            cx: String((det.norm_x1 + det.norm_x2) * 0.5),
                            cy: String((det.norm_y1 + det.norm_y2) * 0.5),
                            x1: String(det.norm_x1),
                            y1: String(det.norm_y1),
                            x2: String(det.norm_x2),
                            y2: String(det.norm_y2),
                            source: srcMode,
                          })
                          const toDataUrl = (blob) => new Promise((resolve, reject) => {
                            const reader = new FileReader()
                            reader.onload = () => resolve(String(reader.result || ''))
                            reader.onerror = () => reject(reader.error || new Error('Crop encoding failed'))
                            reader.readAsDataURL(blob)
                          })
                          Promise.all([toDataUrl(vehicleBlob), toDataUrl(plateBlob)])
                            .then(([vehicleData, plateData]) => fetch(`/api/cameras/${targetCam}/ocr-crop?${params}`, {
                              method: 'POST',
                              headers: { 'Content-Type': 'application/json' },
                              body: JSON.stringify({
                                vehicle_crop: vehicleData.split(',').pop(),
                                plate_crop: plateData.split(',').pop(),
                              }),
                            }))
                            .then(async (resp) => {
                              const result = await resp.json().catch(() => null)
                              finishCapture(Boolean(resp && resp.ok && result?.queued))
                              if (resp && !resp.ok) console.warn(`ANPR crop upload failed (${resp.status})`)
                            })
                            .catch((err) => {
                              finishCapture(false)
                              console.warn('ANPR crop upload failed', err)
                            })
                        }, 'image/jpeg', isCustomFeed ? 0.99 : 0.97)
                      }, 'image/jpeg', isCustomFeed ? 0.99 : 0.94)
                    }
                  }

                  // Crop high-res vehicle & plate ROI thumbnails directly from native HD video element
                  if (onDetectionsRef.current) {
                    if (!cropCanvasRef.current || cropCanvasRef.current.width !== 480) {
                      const cc = document.createElement('canvas')
                      cc.width = 480
                      cc.height = 304
                      cropCanvasRef.current = cc
                    }
                    if (!plateCropCanvasRef.current || plateCropCanvasRef.current.width !== 340) {
                      const pc = document.createElement('canvas')
                      pc.width = 340
                      pc.height = 102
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

                    const nowMs = Date.now()
                    const thumbnailInterval = isCustomFeed ? 500 : 400
                    const shouldGenThumbnails = nowMs - lastCropTimeRef.current >= thumbnailInterval
                    if (shouldGenThumbnails) {
                      lastCropTimeRef.current = nowMs
                    }

                    const liveInspectorVehicles = detected.slice(0, 8).map((det, idx) => {
                      const sx = Math.max(0, Math.floor(det.norm_x1 * srcW))
                      const sy = Math.max(0, Math.floor(det.norm_y1 * srcH))
                      const sw = Math.max(16, Math.min(srcW - sx, Math.ceil((det.norm_x2 - det.norm_x1) * srcW)))
                      const sh = Math.max(14, Math.min(srcH - sy, Math.ceil((det.norm_y2 - det.norm_y1) * srcH)))

                      let cropUrl = ''
                      let plateCropUrl = ''
                      if (shouldGenThumbnails) {
                        try {
                          cCtx.fillStyle = '#090b10'
                          cCtx.fillRect(0, 0, cCanvas.width, cCanvas.height)
                          // Preserve exact vehicle aspect ratio inside 480x304 HD canvas
                          const vScale = Math.min(cCanvas.width / sw, cCanvas.height / sh)
                          const dw = Math.round(sw * vScale)
                          const dh = Math.round(sh * vScale)
                          const dx = Math.round((cCanvas.width - dw) * 0.5)
                          const dy = Math.round((cCanvas.height - dh) * 0.5)
                          cCtx.drawImage(sourceEl, sx, sy, sw, sh, dx, dy, dw, dh)
                          cropUrl = cCanvas.toDataURL('image/jpeg', 0.94)

                          let psx, psy, psw, psh
                          if (det.plate_bbox && det.plate_bbox.length === 4) {
                            const [pbx1, pby1, pbx2, pby2] = det.plate_bbox
                            psx = Math.max(0, Math.floor(pbx1 * srcW) - 4)
                            psy = Math.max(0, Math.floor(pby1 * srcH) - 3)
                            psw = Math.max(16, Math.min(srcW - psx, Math.ceil((pbx2 - pbx1) * srcW) + 8))
                            psh = Math.max(10, Math.min(srcH - psy, Math.ceil((pby2 - pby1) * srcH) + 6))
                          } else {
                            // Keep the fallback ROI tight around the lower plate band.
                            // Sending the bumper and lower vehicle body to OCR reduces
                            // character confidence when the plate detector has no box.
                            psx = Math.max(0, Math.floor(sx + sw * 0.08))
                            psy = Math.max(0, Math.floor(sy + sh * 0.50))
                            psw = Math.max(16, Math.min(srcW - psx, Math.ceil(sw * 0.84)))
                            psh = Math.max(10, Math.min(srcH - psy, Math.ceil(sh * 0.32)))
                          }
                          pCtx.fillStyle = '#090b10'
                          pCtx.fillRect(0, 0, pCanvas.width, pCanvas.height)
                          const pScale = Math.min(pCanvas.width / psw, pCanvas.height / psh)
                          const pdw = Math.round(psw * pScale)
                          const pdh = Math.round(psh * pScale)
                          const pdx = Math.round((pCanvas.width - pdw) * 0.5)
                          const pdy = Math.round((pCanvas.height - pdh) * 0.5)
                          pCtx.drawImage(sourceEl, psx, psy, psw, psh, pdx, pdy, pdw, pdh)
                          plateCropUrl = pCanvas.toDataURL('image/jpeg', 0.95)
                        } catch {}
                      }

                      return {
                        id: det.track_id ? `${cameraId}-trk-${det.track_id}` : `${cameraId}-trk-${idx}-${Math.round(det.tx1 / 18)}`,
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
                    if (shouldGenThumbnails) {
                      onDetectionsRef.current(liveInspectorVehicles)
                    }
                  }

                  // C:\Yolov8 Persistent `track_id` + Best-IoU Matching:
                  const prev = tracksRef.current
                  const matchedDetToPrev = new Map()
                  const usedPrev = new Set()

                  // 1. First match by exact persistent `track_id` (`car_id`) from backend SORT tracker
                  for (let dIdx = 0; dIdx < detected.length; dIdx++) {
                    const det = detected[dIdx]
                    if (det.track_id != null) {
                      for (let pIdx = 0; pIdx < prev.length; pIdx++) {
                        if (!usedPrev.has(pIdx) && prev[pIdx].track_id === det.track_id) {
                          matchedDetToPrev.set(dIdx, pIdx)
                          usedPrev.add(pIdx)
                          break
                        }
                      }
                    }
                  }

                  // 2. Fallback to Global Best-IoU Matching for any remaining unmatched detections
                  const candidatePairs = []
                  for (let dIdx = 0; dIdx < detected.length; dIdx++) {
                    if (matchedDetToPrev.has(dIdx)) continue
                    const det = detected[dIdx]
                    const dArea = Math.max(1, (det.tx2 - det.tx1) * (det.ty2 - det.ty1))
                    for (let pIdx = 0; pIdx < prev.length; pIdx++) {
                      if (usedPrev.has(pIdx)) continue
                      const old = prev[pIdx]
                      const ix1 = Math.max(det.tx1, old.tx1)
                      const iy1 = Math.max(det.ty1, old.ty1)
                      const ix2 = Math.min(det.tx2, old.tx2)
                      const iy2 = Math.min(det.ty2, old.ty2)
                      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
                      if (inter <= 0) continue
                      const oArea = Math.max(1, (old.tx2 - old.tx1) * (old.ty2 - old.ty1))
                      const iou = inter / (dArea + oArea - inter)
                      if (iou >= 0.22) {
                        candidatePairs.push({ dIdx, pIdx, iou })
                      }
                    }
                  }
                  candidatePairs.sort((a, b) => b.iou - a.iou)
                  for (const pair of candidatePairs) {
                    if (!matchedDetToPrev.has(pair.dIdx) && !usedPrev.has(pair.pIdx)) {
                      matchedDetToPrev.set(pair.dIdx, pair.pIdx)
                      usedPrev.add(pair.pIdx)
                    }
                  }

                  // Helper to capture `license_crop` mini canvas (`visualize.py` floating plate thumbnail)
                  const captureMiniPlateCanvas = (det, existingCanvas) => {
                    if (!det.plate_bbox || det.plate_bbox.length !== 4 || srcW < 32 || srcH < 32) {
                      return existingCanvas || null
                    }
                    try {
                      const mini = existingCanvas || document.createElement('canvas')
                      mini.width = 160
                      mini.height = 48
                      const mCtx = mini.getContext('2d')
                      const [pbx1, pby1, pbx2, pby2] = det.plate_bbox
                      const psx = Math.max(0, Math.floor(pbx1 * srcW) - 2)
                      const psy = Math.max(0, Math.floor(pby1 * srcH) - 1)
                      const psw = Math.max(12, Math.min(srcW - psx, Math.ceil((pbx2 - pbx1) * srcW) + 4))
                      const psh = Math.max(8, Math.min(srcH - psy, Math.ceil((pby2 - pby1) * srcH) + 2))
                      mCtx.imageSmoothingEnabled = true
                      mCtx.imageSmoothingQuality = 'high'
                      mCtx.drawImage(sourceEl, psx, psy, psw, psh, 0, 0, mini.width, mini.height)
                      return mini
                    } catch {
                      return existingCanvas || null
                    }
                  }

                  const merged = []
                  for (let dIdx = 0; dIdx < detected.length; dIdx++) {
                    const det = detected[dIdx]
                    const bestIdx = matchedDetToPrev.has(dIdx) ? matchedDetToPrev.get(dIdx) : -1

                    if (bestIdx !== -1) {
                      const old = prev[bestIdx]
                      const hasPlate = Boolean(det.plate_text)
                      const prevPlate = old.plate_text || ''
                      let finalPlate = prevPlate
                      if (hasPlate) {
                        if (!prevPlate || det.plate_text.length >= prevPlate.length) {
                          finalPlate = det.plate_text
                        }
                      }

                      const jumpDist = Math.hypot(det.tx1 - old.x1, det.ty1 - old.y1)
                      merged.push({
                        ...old,
                        track_id: det.track_id || old.track_id || null,
                        // Let renderLoop lerp handle all smoothing — direct target update only
                        tx1: det.tx1,
                        ty1: det.ty1,
                        tx2: det.tx2,
                        ty2: det.ty2,
                        targetAt: det.targetAt,
                        velocityX: det.velocityX,
                        velocityY: det.velocityY,
                        vx: (det.tx1 - old.tx1) * 0.12,
                        vy: (det.ty1 - old.ty1) * 0.12,
                        motion_speed: det.motion_speed,
                        motion_stable: det.motion_stable,
                        style: det.conf >= (old.conf || 0) - 5 ? det.style : old.style,
                        vehicle_type: det.conf >= (old.conf || 0) - 5 ? det.vehicle_type : old.vehicle_type,
                        conf: det.conf,
                        color: det.conf >= (old.conf || 0) - 5 ? det.color : old.color,
                        track_ttl: 4,
                        plate_text: finalPlate,
                        is_threat: Boolean(det.is_threat || old.is_threat || (finalPlate && watchlistSetRef.current?.has(finalPlate.replace(/[^A-Z0-9]/g, '')))),
                      })
                    } else {
                      merged.push({
                        track_id: det.track_id || null,
                        x1: det.tx1,
                        y1: det.ty1,
                        x2: det.tx2,
                        y2: det.ty2,
                        tx1: det.tx1,
                        ty1: det.ty1,
                        tx2: det.tx2,
                        ty2: det.ty2,
                        targetAt: det.targetAt,
                        velocityX: det.velocityX,
                        velocityY: det.velocityY,
                        vx: (det.vx || 0) * 0.15,
                        vy: (det.vy || 0) * 0.15,
                        motion_speed: det.motion_speed,
                        motion_stable: det.motion_stable,
                        style: det.style,
                        vehicle_type: det.vehicle_type,
                        conf: det.conf,
                        color: det.color,
                        track_ttl: 2,
                        plate_text: det.plate_text || '',
                        is_threat: det.is_threat || false,
                      })
                    }
                  }

                  // C:\Yolov8 `add_missing_data.py` client-side missing-frame coasting:
                  for (let pIdx = 0; pIdx < prev.length; pIdx++) {
                    if (usedPrev.has(pIdx)) continue
                    const old = prev[pIdx]
                    if ((old.track_ttl || 0) > 1 && merged.length < 10) {
                      merged.push({
                        ...old,
                        tx1: Math.max(0, Math.min(cw, old.tx1 + (old.vx || 0))),
                        ty1: Math.max(0, Math.min(ch, old.ty1 + (old.vy || 0))),
                        tx2: Math.max(0, Math.min(cw, old.tx2 + (old.vx || 0))),
                        ty2: Math.max(0, Math.min(ch, old.ty2 + (old.vy || 0))),
                        targetAt: responseReceivedAt,
                        track_ttl: old.track_ttl - 1,
                      })
                    }
                  }

                  tracksRef.current = merged
                }
              }
            } catch (e) {
              // Ignore transient fetch errors
            } finally {
              releaseGridSlot()
              detectInFlightRef.current = false
              if (!cancelled && !pausedRef.current && !pauseDetectionRef.current) {
                // Grid overview samples at a controlled rate; the focused
                // inspector keeps ultra-low-latency tracking and OCR capture.
                scheduleNextPass(detectionDelay())
              }
            }

          },
          'image/jpeg',
          isCustomFeed ? 0.82 : 0.76
        )
      } catch (e) {
        releaseGridSlot()
        detectInFlightRef.current = false
        if (!cancelled && !pausedRef.current && !pauseDetectionRef.current) {
          scheduleNextPass(isGridProfile ? 110 : 15)
        }
      }
    }

    runYoloPass()
    return () => {
      cancelled = true
      if (nextTimer) clearTimeout(nextTimer)
      if (abortControllerRef.current) {
        try {
          abortControllerRef.current.abort()
        } catch {}
        abortControllerRef.current = null
      }
    }
  }, [cameraId, isWebcam, useMjpegFallback, paused, pauseDetection, customVideoSrc, highResCapture, processingProfile])

  // 3. 60 FPS Tactical HUD & YOLOv8 Vehicle Bounding Box Overlay (Vehicle Type & Confidence only — no number plates on overlay)
  useEffect(() => {
    const canvas = canvasRef.current
    if (paused || !showAI) {
      if (canvas) {
        const ctx = canvas.getContext('2d')
        ctx.clearRect(0, 0, canvas.width, canvas.height)
      }
      return
    }

    let animId = null

    // Track render timestamps for per-frame delta-time smoothing
    const _raf_last = { t: performance.now() }

    const renderLoop = (now) => {
      if (pausedRef.current) return
      animId = requestAnimationFrame(renderLoop)
      const canvasEl = canvasRef.current
      if (!canvasEl) return

      const cw = canvasEl.width
      const ch = canvasEl.height
      const ctx = canvasEl.getContext('2d')
      ctx.clearRect(0, 0, cw, ch)

      if (!showAI) return

      // Delta-time in seconds, capped to avoid huge jumps after tab-switch
      const dt = Math.min(0.1, (now - _raf_last.t) / 1000)
      _raf_last.t = now

      const activeTracks = tracksRef.current
      const wlSet = watchlistSetRef.current
      activeTracks.forEach((trk) => {
        const projectedX = trk.tx1
        const projectedY = trk.ty1
        const projectedX2 = trk.tx2
        const projectedY2 = trk.ty2
        // --- Smooth, critically-damped box tracking (zero overshoot/oscillation) ---
        if (!Number.isFinite(trk.x1) || Math.abs(projectedX - trk.x1) > cw * 0.45) {
          trk.x1 = projectedX; trk.y1 = projectedY
          trk.x2 = projectedX2; trk.y2 = projectedY2
          trk._vx = 0; trk._vy = 0
        } else {
          const dx = projectedX - trk.x1
          const dy = projectedY - trk.y1
          const dist = Math.hypot(dx, dy)
          const speed = trk.motion_speed || 0
          const posRate = speed > 0.015 ? 32 : (dist > 18 ? 26 : 18)
          const posFactor = 1.0 - Math.exp(-posRate * dt)

          trk.x1 = Math.abs(dx) < 0.35 ? projectedX : trk.x1 + dx * posFactor
          trk.y1 = Math.abs(dy) < 0.35 ? projectedY : trk.y1 + dy * posFactor

          const dwR = projectedX2 - projectedX
          const dhR = projectedY2 - projectedY
          const curW = trk.x2 - trk.x1
          const curH = trk.y2 - trk.y1
          const sizeFactor = 1.0 - Math.exp(-16 * dt)
          trk.x2 = trk.x1 + curW + (dwR - curW) * sizeFactor
          trk.y2 = trk.y1 + curH + (dhR - curH) * sizeFactor
        }

        const { x1, y1, x2, y2, style, conf } = trk
        const bw = x2 - x1
        const bh = y2 - y1
        const normP = String(trk.plate_text || '').replace(/[^A-Z0-9]/g, '').toUpperCase()
        const hasPlate = Boolean(normP && normP.length >= 4)
        const inWl = Boolean(wlSet && normP && wlSet.has(normP))
        const isThreat = Boolean(trk.is_threat || inWl)

        // Professional ANPR Color Scheme:
        // Threat/Watchlist -> Red (#ef4444)
        // Detected Vehicle -> Tactical Emerald Green (#10b981)
        const boxColor = isThreat ? '#ef4444' : '#10b981'

        // Main vehicle bounding box
        ctx.strokeStyle = boxColor
        ctx.lineWidth = isThreat ? 2.8 : 2.2
        ctx.strokeRect(x1, y1, bw, bh)

        // Corner brackets (Tactical HUD style)
        const blen = Math.min(16, Math.max(6, bw * 0.22), Math.max(6, bh * 0.22))
        ctx.strokeStyle = isThreat ? '#ff0000' : '#ffffff'
        ctx.lineWidth = 2.4
        ctx.beginPath()
        ctx.moveTo(x1, y1 + blen); ctx.lineTo(x1, y1); ctx.lineTo(x1 + blen, y1)
        ctx.moveTo(x2 - blen, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + blen)
        ctx.moveTo(x1, y2 - blen); ctx.lineTo(x1, y2); ctx.lineTo(x1 + blen, y2)
        ctx.moveTo(x2 - blen, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - blen)
        ctx.stroke()

        // Clean Vehicle Classification Badge (number plates are kept in the verified log & sidebar, not on moving video boxes)
        const label = isThreat ? `🚨 WATCHLIST [${style} ${conf}%]` : `[${style} ${conf}%]`

        ctx.font = 'bold 11px "JetBrains Mono", monospace'
        const textWidth = ctx.measureText(label).width
        const tagY = Math.max(18, y1 - 5)
        const tagHeight = 18

        ctx.fillStyle = isThreat ? 'rgba(185, 28, 28, 0.95)' : 'rgba(6, 78, 59, 0.95)'
        ctx.fillRect(x1, tagY - tagHeight, textWidth + 12, tagHeight)
        ctx.strokeStyle = boxColor
        ctx.lineWidth = 1.2
        ctx.strokeRect(x1, tagY - tagHeight, textWidth + 12, tagHeight)

        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, x1 + 6, tagY - 4)
      })
    }

    animId = requestAnimationFrame(renderLoop)
    return () => {
      if (animId) cancelAnimationFrame(animId)
    }
  }, [cameraId, showAI, useMjpegFallback, streamStatus, customVideoSrc, paused, highResCapture])

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', backgroundColor: '#070d18', overflow: 'hidden' }}>
      {useMjpegFallback && !customVideoSrc && !isWebcam && !paused ? (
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
          autoPlay={!paused}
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
  const [geminiApiKey, setGeminiApiKey] = useState('')
  const [geminiModel, setGeminiModel] = useState('gemini-2.5-pro')
  const [openaiApiKey, setOpenaiApiKey] = useState('')
  const [openaiModel, setOpenaiModel] = useState('gpt-4o')
  const [anprEngineMode, setAnprEngineMode] = useState('hybrid')
  const [visionProvider, setVisionProvider] = useState('groq')
  const [llmQualityFilter, setLlmQualityFilter] = useState(true)
  const [saveStatus, setSaveStatus] = useState('')
  const [activeStreams, setActiveStreams] = useState(new Set())
  const [multiStreamEnabled, setMultiStreamEnabled] = useState(true)
  const [singleFeedOnly, setSingleFeedOnly] = useState(false)
  const [singleFeedCamId, setSingleFeedCamId] = useState('cam-live')
  const [allFeedsStopped, setAllFeedsStopped] = useState(false)
  const [feedMode, setFeedMode] = useState('ai')
  const [currentPage, setCurrentPage] = useState(1)
  const [pageSize, setPageSize] = useState(8)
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
      if (!allFeedsStopped) {
        fetchCapturedFrames(selectedCaptureCam, captureSourceMode)
      }
    }, showCapturesModal ? 1000 : 1800)
    return () => clearInterval(capInterval)
  }, [selectedCaptureCam, captureSourceMode, showCapturesModal, allFeedsStopped])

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
    if (!customVideoMode) return ''
    const specific = cameraCustomVideos[cameraId]
    if (specific) {
      return `/api/custom-feeds/stream?path=${encodeURIComponent(specific)}`
    }
    if (defaultCustomVideo) {
      return `/api/custom-feeds/stream?path=${encodeURIComponent(defaultCustomVideo)}`
    }
    return ''
  }

  const manuallyPausedRef = useRef(new Set())
  const initializedStreamsRef = useRef(false)

  useEffect(() => {
    if (cameras.length > 0 && !initializedStreamsRef.current) {
      initializedStreamsRef.current = true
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
    setLiveFrameVehicles([])
    setInspectedCamId(cameraId)
    // If all feeds are stopped or this camera was manually paused, do NOT secretly unpause it just by opening the inspector
    if (allFeedsStopped || manuallyPausedRef.current.has(cameraId)) {
      return
    }
    fetch(`/api/feeds/pause?camera_id=${encodeURIComponent(cameraId)}&paused=false`, { method: 'POST' }).catch(() => {})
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
  }

  const handleStopAllFeeds = async () => {
    cameras.forEach(c => manuallyPausedRef.current.add(c.camera_id))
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
    manuallyPausedRef.current.clear()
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
      manuallyPausedRef.current.delete(targetCam)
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
        setActiveStreams(new Set(displayCameras.filter(c => !manuallyPausedRef.current.has(c.camera_id)).map(c => c.camera_id)))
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
    manuallyPausedRef.current.delete(cameraId)
    setAllFeedsStopped(false)
    setSingleFeedCamId(cameraId)
    setActiveStreams(new Set([cameraId]))
    if (inspectedCamId || singleFeedOnly) {
      setInspectedCamId(cameraId)
    }
    try {
      await fetch(`/api/feeds/pause?camera_id=${encodeURIComponent(cameraId)}&paused=false`, { method: 'POST' })
      await fetch(`/api/feeds/single-mode?enabled=true&camera_id=${encodeURIComponent(cameraId)}`, { method: 'POST' })
    } catch {
      // ignore
    }
  }

  // Callback receiving real-time YOLOv8 detections + cropped thumbnails from the Expanded Big Window
  const handleInspectorDetections = (vehicles) => {
    if (allFeedsStopped || (inspectedCamId && !activeStreams.has(inspectedCamId))) {
      return
    }
    setLiveFrameVehicles(vehicles || [])
    if (!inspectedCamId || !Array.isArray(vehicles) || vehicles.length === 0) return

    const now = Date.now()
    // Append distinct real detected vehicles to the camera's live session log every ~220ms (instant UI response)
    if (now - lastCaptureTimeRef.current >= 220) {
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
    setActiveStreams(new Set(targetCams.filter(c => !manuallyPausedRef.current.has(c.camera_id)).map(c => c.camera_id)))
  }

  const toggleStream = (cameraId, e) => {
    if (e) e.stopPropagation()
    if (allFeedsStopped) {
      manuallyPausedRef.current.delete(cameraId)
      setAllFeedsStopped(false)
      setSingleFeedCamId(cameraId)
      setActiveStreams(new Set([cameraId]))
      fetch(`/api/feeds/pause?camera_id=${encodeURIComponent(cameraId)}&paused=false`, { method: 'POST' }).catch(() => {})
      fetch(`/api/feeds/resume?camera_id=${encodeURIComponent(cameraId)}`, { method: 'POST' }).catch(() => {})
      return
    }
    const currentlyActive = activeStreams.has(cameraId)
    if (currentlyActive) {
      // PAUSE this camera: freeze <video> & immediately halt backend frame capture + OCR for this camera
      manuallyPausedRef.current.add(cameraId)
      setActiveStreams(prev => {
        const next = new Set(prev)
        next.delete(cameraId)
        return next
      })
      fetch(`/api/feeds/pause?camera_id=${encodeURIComponent(cameraId)}&paused=true`, { method: 'POST' }).catch(() => {})
    } else {
      // RESUME this camera
      manuallyPausedRef.current.delete(cameraId)
      if (singleFeedOnly || !multiStreamEnabled) {
        setSingleFeedCamId(cameraId)
        setActiveStreams(new Set([cameraId]))
        fetch(`/api/feeds/pause?camera_id=${encodeURIComponent(cameraId)}&paused=false`, { method: 'POST' }).catch(() => {})
        fetch(`/api/feeds/single-mode?enabled=true&camera_id=${encodeURIComponent(cameraId)}`, { method: 'POST' }).catch(() => {})
      } else {
        setActiveStreams(prev => {
          const next = new Set(prev)
          next.add(cameraId)
          return next
        })
        fetch(`/api/feeds/pause?camera_id=${encodeURIComponent(cameraId)}&paused=false`, { method: 'POST' }).catch(() => {})
      }
    }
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
      if (targetCam && !manuallyPausedRef.current.has(targetCam)) {
        setActiveStreams(new Set([targetCam]))
      }
      return
    }
    if (displayCameras.length > 0) {
      setActiveStreams(prev => {
        const next = new Set(prev)
        displayCameras.forEach(c => {
          if (!manuallyPausedRef.current.has(c.camera_id)) {
            next.add(c.camera_id)
          }
        })
        return next
      })
    }
  }, [currentPage, pageSize, selectedZone, cameras.length, allFeedsStopped, singleFeedOnly])

  const fetchCameraEvents = async () => {
    if (allFeedsStopped) return
    try {
      if (inspectedCamId) {
        const res = await fetch(`/api/cameras/${inspectedCamId}/events?limit=30`)
        if (res.ok) {
          const list = await res.json()
          setCameraEvents(prev => ({ ...prev, [inspectedCamId]: list }))
        }
        return
      }
      // Single HTTP request for all cameras instead of 31 parallel HTTP/1.1 requests that block WebRTC & /detect!
      const res = await fetch('/api/events?limit=150')
      if (res.ok) {
        const allList = await res.json()
        const grouped = {}
        if (Array.isArray(allList)) {
          for (const evt of allList) {
            const cid = evt.camera_id
            if (!cid) continue
            if (!grouped[cid]) grouped[cid] = []
            if (grouped[cid].length < 25) grouped[cid].push(evt)
          }
        }
        setCameraEvents(prev => ({ ...prev, ...grouped }))
      }
    } catch {
      /* ignore */
    }
  }

  useEffect(() => {
    if (allFeedsStopped) return
    fetchCameraEvents()
    const id = setInterval(fetchCameraEvents, inspectedCamId ? 1500 : 3000)
    return () => clearInterval(id)
  }, [selectedZone, cameras.length, currentPage, pageSize, inspectedCamId, allFeedsStopped, activeStreams])

  const handleManualRefresh = async () => {
    setIsRefreshing(true)
    await fetchCameraEvents()
    await fetchCustomFeeds()
    setTimeout(() => setIsRefreshing(false), 400)
  }

  useEffect(() => {
    fetch('/api/settings/live-source')
      .then(r => (r.ok ? r.json() : null))
      .then(d => {
        if (d?.anpr_engine_mode) setAnprEngineMode(d.anpr_engine_mode)
        if (d?.vision_provider) setVisionProvider(d.vision_provider)
        if (typeof d?.llm_quality_filter === 'boolean') setLlmQualityFilter(d.llm_quality_filter)
        if (d?.gemini_api_key) setGeminiApiKey(d.gemini_api_key)
        if (d?.gemini_model) setGeminiModel(d.gemini_model)
        if (d?.openai_api_key) setOpenaiApiKey(d.openai_api_key)
        if (d?.openai_model) setOpenaiModel(d.openai_model)
        if (d?.groq_api_key) setGroqApiKey(d.groq_api_key)
      })
      .catch(() => {})
  }, [])

  const handleSaveSettings = async (mode) => {
    setSaveStatus('Saving & Connecting...')
    const cleanEmail = sentinelEmail.replace('%40', '@').trim()
    try {
      const res = await fetch(
        `/api/settings/live-source?gemini_api_key=${encodeURIComponent(geminiApiKey.trim())}&gemini_model=${encodeURIComponent(geminiModel.trim())}&groq_api_key=${encodeURIComponent(groqApiKey.trim())}&openai_api_key=${encodeURIComponent(openaiApiKey.trim())}&openai_model=${encodeURIComponent(openaiModel.trim())}&anpr_engine_mode=${encodeURIComponent(anprEngineMode)}&vision_provider=${encodeURIComponent(visionProvider)}&llm_quality_filter=${encodeURIComponent(llmQualityFilter)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            mode,
            sentinel_email: cleanEmail,
            sentinel_password: sentinelPassword,
            custom_rtsp_url: customRtspUrl,
            gemini_api_key: geminiApiKey.trim(),
            gemini_model: geminiModel.trim(),
            openai_api_key: openaiApiKey.trim(),
            openai_model: openaiModel.trim(),
            groq_api_key: groqApiKey.trim(),
            vision_provider: visionProvider,
            llm_quality_filter: llmQualityFilter,
          }),
        }
      )
      if (res.ok) {
        setSentinelEmail(cleanEmail)
        setSaveStatus(`Saved! ${anprEngineMode.toUpperCase()} • ${visionProvider.toUpperCase()} first (.env updated)`)
        setActiveStreams(new Set(filteredCameras.map(c => c.camera_id)))
        setTimeout(() => { setSaveStatus(''); setShowSettingsModal(false) }, 950)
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
      const isThr = Boolean(ev.is_threat)
      list.push({
        id: ev.event_id || `ev-${ev.plate_number}-${ev.detected_at}`,
        plate_number: ev.plate_number || '',
        style: ev.model ? ev.model.split('(')[0].trim() : getVehicleBadge(ev.vehicle_type).label,
        vehicle_type: ev.vehicle_type || 'car',
        vehicle_brand: ev.vehicle_brand || '',
        vehicle_model_name: ev.vehicle_model_name || '',
        plate_country: ev.plate_country || '',
        vision_vehicle_type: ev.vision_vehicle_type || '',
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
      const isThr = Boolean(sItem.is_threat)
      list.push({
        id: sItem.log_id,
        plate_number: sItem.plate_number || '',
        style: sItem.style,
        vehicle_type: sItem.vehicle_type,
        vehicle_brand: sItem.vehicle_brand || '',
        vehicle_model_name: sItem.vehicle_model_name || '',
        plate_country: sItem.plate_country || '',
        vision_vehicle_type: sItem.vision_vehicle_type || '',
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

  const modalCaptureItems = React.useMemo(() => {
    const persistedItems = Array.isArray(capturedItems) ? capturedItems : []
    const persistedPlateKeys = new Set(
      persistedItems
        .filter(item => item?.plate_number)
        .map(item => `${item.camera_id}:${String(item.plate_number).replace(/[^A-Z0-9]/gi, '').toUpperCase()}`)
    )
    const liveVerifiedItems = Object.values(capturedSessionLog || {})
      .flatMap(items => Array.isArray(items) ? items : [])
      .filter(item => item?.plate_number && item?.cropUrl)
      .filter(item => {
        const key = `${item.camera_id}:${String(item.plate_number).replace(/[^A-Z0-9]/gi, '').toUpperCase()}`
        return !persistedPlateKeys.has(key)
      })
      .map(item => ({
        id: `session-${item.log_id}`,
        source: captureSourceMode,
        camera_id: item.camera_id,
        filename: `live-verified-${item.camera_id}-${item.log_id}.jpg`,
        plate_number: item.plate_number,
        vehicle_class: item.style || item.vehicle_type || 'VEHICLE',
        confidence: item.conf || 0,
        is_threat: Boolean(item.is_threat),
        vehicle_brand: item.vehicle_brand || '',
        vehicle_model: item.vehicle_model_name || '',
        plate_country: item.plate_country || inferCaptureCountry(item.plate_number),
        vision_vehicle_type: item.vision_vehicle_type || '',
        captured_at: item.detected_at,
        mtime: Date.parse(item.detected_at || '') || 0,
        image_url: item.cropUrl,
        is_live_verified: true,
      }))

    return [...liveVerifiedItems, ...persistedItems]
  }, [capturedItems, capturedSessionLog, captureSourceMode])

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
                title="Authenticated WebRTC/WHEP live stream with RTSP-backed recovery"
              >
                <Radio size={13} />
                <span>Authenticated Live</span>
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
                  background: 'rgba(18, 21, 28, 0.9)',
                  border: '1px solid rgba(129, 140, 248, 0.25)',
                  borderRadius: '8px',
                  padding: '12px',
                  fontSize: '12px',
                  color: '#d4d4d8',
                  lineHeight: 1.5,
                }}
              >
                <div>
                  Place your `.mp4`, `.mov`, `.avi`, or `.mkv` videos inside your project folder:{' '}
                  <code style={{ color: '#818cf8', fontWeight: 700 }}>{projectFolderPath}</code> (or click{' '}
                  <strong>Upload Video to Project</strong> below).
                </div>
                <div style={{ marginTop: '4px', color: '#a1a1aa' }}>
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
                      background: 'rgba(27, 31, 42, 0.9)',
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

                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  {customVideoMode || Object.keys(cameraCustomVideos).length > 0 ? (
                    <button
                      onClick={() => {
                        applyCustomFeedSelection({ enabled: false, default_video: '', apply_all: true })
                        setCameraCustomVideos({})
                        setDefaultCustomVideo('')
                      }}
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
                          background: isGlobalSelected || isCamSelected ? 'rgba(88, 28, 135, 0.32)' : 'rgba(18, 21, 28, 0.75)',
                          border: isGlobalSelected || isCamSelected ? '1px solid #c084fc' : '1px solid rgba(51, 65, 85, 0.7)',
                        }}
                      >
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                            <span style={{ fontWeight: 700, color: '#f4f4f6', fontSize: '13px' }}>{vid.filename}</span>
                            <span
                              style={{
                                fontSize: '10px',
                                padding: '1px 6px',
                                borderRadius: '4px',
                                background: vid.is_custom_folder ? 'rgba(168, 85, 247, 0.25)' : 'rgba(129, 140, 248, 0.15)',
                                color: vid.is_custom_folder ? '#e9d5ff' : '#7dd3fc',
                                border: '1px solid rgba(255,255,255,0.12)',
                              }}
                            >
                              {vid.folder}
                            </span>
                            <span style={{ fontSize: '11px', color: '#a1a1aa' }}>{vid.size_mb} MB</span>
                          </div>
                          <span style={{ fontSize: '11px', color: '#71717a', fontFamily: 'monospace' }}>{vid.rel_path}</span>
                        </div>

                        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                          <button
                            onClick={() => {
                              const isCurrentlyAssigned = cameraCustomVideos[targetCamId] === vid.rel_path
                              applyCustomFeedSelection({
                                enabled: customVideoMode,
                                camera_id: targetCamId,
                                video_path: isCurrentlyAssigned ? '' : vid.rel_path,
                              })
                            }}
                            style={{
                              padding: '5px 10px',
                              borderRadius: '5px',
                              fontSize: '11px',
                              fontWeight: 600,
                              cursor: 'pointer',
                              border: isCamSelected ? '1px solid #34d399' : '1px solid rgba(129, 140, 248, 0.4)',
                              background: isCamSelected ? 'rgba(6, 78, 59, 0.65)' : 'rgba(18, 21, 28, 0.9)',
                              color: isCamSelected ? '#6ee7b7' : '#818cf8',
                            }}
                            title={isCamSelected ? `Remove this video from ${targetCamId.toUpperCase()}` : `Play this video on ${targetCamId.toUpperCase()} with full AI + ANPR pipeline`}
                          >
                            {isCamSelected ? `✓ On ${targetCamId.toUpperCase()} (Click to Remove)` : `Use on ${targetCamId.toUpperCase()}`}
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
                    background: captureSourceMode === 'live' ? 'rgba(6, 78, 59, 0.55)' : 'rgba(18, 21, 28, 0.75)',
                    color: captureSourceMode === 'live' ? '#ecfdf5' : '#a1a1aa',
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
                    background: captureSourceMode === 'custom' ? 'rgba(88, 28, 135, 0.55)' : 'rgba(18, 21, 28, 0.75)',
                    color: captureSourceMode === 'custom' ? '#f3e8ff' : '#a1a1aa',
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
                  background: 'rgba(18, 21, 28, 0.9)',
                  border: captureSourceMode === 'custom' ? '1px solid rgba(192, 132, 252, 0.35)' : '1px solid rgba(16, 185, 129, 0.3)',
                  borderRadius: '8px',
                  padding: '10px 12px',
                  fontSize: '12px',
                  color: '#d4d4d8',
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
                    <code style={{ color: '#818cf8', fontWeight: 700 }}>
                      {selectedCaptureCam === 'all'
                        ? captureRootFolder
                        : `${captureRootFolder}\\${selectedCaptureCam}`}
                    </code>
                  </div>
                  <div style={{ fontSize: '11px', color: '#a1a1aa', marginTop: '3px' }}>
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
                      background: capturesOnlyPlates ? 'rgba(6, 78, 59, 0.65)' : 'rgba(27, 31, 42, 0.85)',
                      color: capturesOnlyPlates ? '#6ee7b7' : '#d4d4d8',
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
                      border: '1px solid rgba(129, 140, 248, 0.35)',
                      background: 'rgba(18, 21, 28, 0.9)',
                      color: '#818cf8',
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
                    border: selectedCaptureCam === 'all' ? '1px solid #818cf8' : '1px solid rgba(71, 85, 105, 0.5)',
                    background: selectedCaptureCam === 'all' ? 'rgba(14, 116, 144, 0.5)' : 'rgba(18, 21, 28, 0.8)',
                    color: selectedCaptureCam === 'all' ? '#fff' : '#a1a1aa',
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
                          : 'rgba(18, 21, 28, 0.6)',
                        color: active ? '#ecfdf5' : f.total_captures > 0 ? '#6ee7b7' : '#71717a',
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
                {modalCaptureItems
                  .filter(item => (selectedCaptureCam === 'all' || item.camera_id === selectedCaptureCam) && (!capturesOnlyPlates || Boolean(item.plate_number)))
                  .map(item => (
                    <div
                      key={item.id}
                      style={{
                        background: item.is_threat ? 'rgba(127, 29, 29, 0.32)' : 'rgba(18, 21, 28, 0.85)',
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
                      <div className="capture-card-details">
                        <div className="capture-card-heading">
                          <span className="capture-camera-chip">
                            {item.camera_id.toUpperCase()}
                            {item.is_live_verified && <span style={{ marginLeft: '4px', color: '#6ee7b7' }}>LIVE VERIFIED</span>}
                          </span>
                          <span className="capture-class-confidence">
                            {item.vehicle_class} <span>{item.confidence}%</span>
                          </span>
                        </div>

                        <div className="capture-meta-tile capture-license-tile">
                          <div className="capture-plate-content">
                            <span className="capture-field-label">Licence Plate:</span>
                            {item.plate_number ? (
                              <div className={`hsrp-plate-badge ${item.is_threat ? 'hsrp-threat' : ''}`}>
                                <span className="hsrp-num">{item.plate_number}</span>
                              </div>
                            ) : (
                              <span className="capture-unknown-value">Not detected</span>
                            )}
                          </div>
                          {item.plate_number && onSelectVehicle && (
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

                        <div className="capture-meta-grid">
                          <div className="capture-meta-tile">
                            <span className="capture-field-label">Country:</span>
                            <strong title={item.plate_country || inferCaptureCountry(item.plate_number) || 'Unknown'}>
                              {item.plate_country || inferCaptureCountry(item.plate_number) || 'Unknown'}
                            </strong>
                          </div>
                          <div className="capture-meta-tile">
                            <span className="capture-field-label">Vehicle Type:</span>
                            <strong>{getVehicleBadge(item.vision_vehicle_type || item.vehicle_class || 'car').short}</strong>
                          </div>
                        </div>

                        <div className="capture-meta-detail">
                          <Camera size={13} />
                          <div className="capture-meta-detail-copy">
                            <span className="capture-field-label">Detection camera</span>
                            <strong title={item.source === 'custom' ? 'Custom feed' : cameras.find(camera => camera.camera_id === item.camera_id)?.name || item.camera_id}>
                              {item.source === 'custom'
                                ? 'Custom feed'
                                : (cameras.find(camera => camera.camera_id === item.camera_id)?.name || item.camera_id.toUpperCase())}
                            </strong>
                          </div>
                        </div>

                        <div className="capture-meta-detail">
                          <Clock3 size={13} />
                          <div className="capture-meta-detail-copy">
                            <span className="capture-field-label">Detection time</span>
                            <strong>
                              {item.captured_at
                                ? new Date(item.captured_at).toLocaleString(undefined, {
                                    month: 'short', day: 'numeric', year: 'numeric',
                                    hour: 'numeric', minute: '2-digit', second: '2-digit',
                                  })
                                : 'Unknown'}
                            </strong>
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}

                {modalCaptureItems.filter(item => (selectedCaptureCam === 'all' || item.camera_id === selectedCaptureCam) && (!capturesOnlyPlates || Boolean(item.plate_number))).length === 0 && (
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
                          border: '1px solid #818cf8',
                          color: '#f4f4f6',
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
              <span className="modal-title">Camera Feed Source &amp; Gemini 3.1 Pro Vision AI</span>
              <button className="btn-icon-ghost" onClick={() => setShowSettingsModal(false)}>
                <X size={16} />
              </button>
            </div>
            <div className="modal-tabs">
              {['gemini', 'sentinel', 'webcam', 'custom'].map(t => (
                <button key={t} className={`modal-tab ${activeTab === t ? 'active' : ''}`} onClick={() => setActiveTab(t)}>
                  {t === 'gemini' ? <><Sparkles size={12} /> Gemini 3.1 Pro Vision AI</> :
                   t === 'sentinel' ? <><Globe size={12} /> Sentinel Grid</> :
                   t === 'webcam' ? <><Camera size={12} /> Webcam</> :
                   <><Radio size={12} /> Custom RTSP</>}
                </button>
              ))}
            </div>
            <div className="modal-body">
              {activeTab === 'gemini' && (
                <div className="tab-pane">
                  <p className="tab-desc">
                    Choose a cloud reader order for live OCR, or use Local AI Only for fully offline plate reading.
                  </p>
                  <div className="form-group">
                    <label>ANPR Engine Mode (<code>ANPR_ENGINE_MODE</code> in <code>.env</code>)</label>
                    <select
                      value={anprEngineMode}
                      onChange={e => setAnprEngineMode(e.target.value)}
                      className="form-input"
                    >
                      <option value="hybrid">HYBRID — Selected cloud reader + Local FastPlateOCR &amp; PP-OCRv4</option>
                      <option value="local">LOCAL AI ONLY — 100% Local FastPlateOCR CCT-XS + PP-OCRv4 (0 Tokens, Unlimited)</option>
                      <option value="llm">CLOUD PRIMARY — Selected cloud reader, then local fallback</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label>Cloud Vision Provider (first choice for live OCR)</label>
                    <select
                      value={visionProvider}
                      onChange={e => setVisionProvider(e.target.value)}
                      className="form-input"
                      disabled={anprEngineMode === 'local'}
                    >
                      <option value="groq">Groq Vision first — higher live request capacity</option>
                      <option value="gemini">Google Gemini Vision first — higher-detail fallback</option>
                      <option value="gpt">GPT Vision first — OpenAI Responses API</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={llmQualityFilter}
                        onChange={e => setLlmQualityFilter(e.target.checked)}
                        disabled={anprEngineMode === 'local'}
                      />
                      Send only qualified plate crops to cloud OCR
                    </label>
                    <p className="tab-desc">Requires a localized plate with adequate size, focus, and contrast. Filtered frames are saved and still receive local OCR.</p>
                  </div>
                  <button className="btn-modal-action" onClick={() => handleSaveSettings('sentinel')} style={{ marginTop: '16px' }}>
<Check size={13} /> Save ANPR Engine &amp; .env Config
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
                    <Check size={13} /> Connect Global Custom Feed
                  </button>

                  <div className="form-group" style={{ marginTop: '20px', borderTop: '1px solid rgba(255,255,255,0.1)', paddingTop: '20px' }}>
                    <label>Per-Camera Custom Video File (Override for Simulation)</label>
                    <p style={{ fontSize: '11px', color: '#888', marginBottom: '8px' }}>Assign a unique local .mp4 video feed to a specific camera ID.</p>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                      <select id="camOverrideSelect" className="form-input" style={{ width: '100%' }}>
                        {cameras.map(c => <option key={c.camera_id} value={c.camera_id}>{c.camera_id.toUpperCase()} - {c.name}</option>)}
                      </select>
                      <input type="file" id="camOverrideFile" className="form-input" accept="video/mp4,video/x-m4v,video/*" />
                      <button className="btn-action" style={{ background: '#3291ff', color: 'white', padding: '0 16px', borderRadius: '4px', border: 'none', cursor: 'pointer', fontWeight: 600 }} onClick={async () => {
                        const camId = document.getElementById('camOverrideSelect').value;
                        const file = document.getElementById('camOverrideFile').files[0];
                        if (!file) return alert('Select a file first');
                        const formData = new FormData();
                        formData.append('file', file);
                        const btn = document.getElementById('uploadFeedBtn');
                        const oldTxt = btn.innerText;
                        btn.innerText = 'Uploading...';
                        try {
                            const res = await fetch(`/api/settings/cameras/${camId}/upload-custom-feed`, { method: 'POST', body: formData });
                            if (res.ok) alert(`Success! ${camId} is now streaming from ${file.name}`);
                            else alert('Upload failed');
                        } catch(e) { alert(e); }
                        btn.innerText = oldTxt;
                      }} id="uploadFeedBtn">Upload</button>
                    </div>
                  </div>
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
                  onClick={(e) => toggleStream(inspectedCam.camera_id, e)}
                  style={{
                    borderColor: (!allFeedsStopped && activeStreams.has(inspectedCam.camera_id)) ? 'rgba(245, 158, 11, 0.75)' : 'rgba(16, 185, 129, 0.75)',
                    background: (!allFeedsStopped && activeStreams.has(inspectedCam.camera_id)) ? 'rgba(217, 119, 6, 0.65)' : 'rgba(5, 150, 105, 0.65)',
                    color: '#ffffff',
                  }}
                  title={(!allFeedsStopped && activeStreams.has(inspectedCam.camera_id)) ? 'Pause this camera video & stop capturing frames' : 'Resume this camera video & frame capture'}
                >
                  {(!allFeedsStopped && activeStreams.has(inspectedCam.camera_id)) ? <Pause size={12} /> : <Play size={12} />}
                  <span>{(!allFeedsStopped && activeStreams.has(inspectedCam.camera_id)) ? 'Pause Camera' : 'Resume Camera'}</span>
                </button>
                <button
                  className="btn-stage-action"
                  onClick={handleToggleSingleFeedOnly}
                  style={{
                    borderColor: singleFeedOnly ? 'rgba(129, 140, 248, 0.85)' : undefined,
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
                  <span>{allFeedsStopped ? 'Resume All' : 'Stop All Feeds'}</span>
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

            {/* Large High-Resolution Video + 60 FPS YOLOv8 Canvas (Freezes on exact frame when paused) */}
            <div className="inspector-video-viewport" style={{ position: 'relative' }}>
              <RealTimeAICanvasPlayer
                cameraId={inspectedCam.camera_id}
                cameraName={inspectedCam.name}
                showAI={feedMode === 'ai'}
                events={inspectedBackendEvents}
                paused={allFeedsStopped || !activeStreams.has(inspectedCam.camera_id)}
                pauseDetection={allFeedsStopped || !activeStreams.has(inspectedCam.camera_id) || feedMode !== 'ai'}
                onRealTimeDetections={handleInspectorDetections}
                customVideoSrc={getCustomVideoUrlForCamera(inspectedCam.camera_id)}
                highResCapture={true}
                processingProfile="inspector"
                watchlistSet={watchlistSet}
                onAlertTriggered={onAlertTriggered}
                className="cctv-feed-img"
              />

              {(allFeedsStopped || !activeStreams.has(inspectedCam.camera_id)) && (
                <div
                  style={{
                    position: 'absolute',
                    inset: 0,
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '12px',
                    background: 'rgba(11, 15, 25, 0.58)',
                    backdropFilter: 'blur(3px)',
                    color: '#f8fafc',
                    textAlign: 'center',
                    padding: '24px',
                    zIndex: 20,
                  }}
                >
                  <div
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '8px',
                      padding: '6px 14px',
                      borderRadius: '999px',
                      background: 'rgba(239, 68, 68, 0.22)',
                      border: '1px solid rgba(248, 113, 113, 0.65)',
                      color: '#fecaca',
                      fontSize: '12px',
                      fontWeight: 800,
                      letterSpacing: '0.6px',
                    }}
                  >
                    <Pause size={14} />
                    <span>VIDEO &amp; FRAME CAPTURE PAUSED ({inspectedCam.camera_id.toUpperCase()})</span>
                  </div>
                  <div style={{ fontSize: '12.5px', color: '#cbd5e1', maxWidth: '460px' }}>
                    Video playback and background vehicle/plate image captures are completely stopped on this frame.
                  </div>
                  <div style={{ display: 'flex', gap: '10px', marginTop: '4px' }}>
                    <button
                      onClick={(e) => toggleStream(inspectedCam.camera_id, e)}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '7px',
                        padding: '8px 16px',
                        borderRadius: '8px',
                        fontSize: '12.5px',
                        fontWeight: 700,
                        cursor: 'pointer',
                        border: '1px solid rgba(99, 91, 255, 0.8)',
                        background: 'linear-gradient(135deg, #635BFF, #3B82F6)',
                        color: '#ffffff',
                        boxShadow: '0 6px 18px rgba(99, 91, 255, 0.35)',
                      }}
                    >
                      <Play size={14} />
                      <span>Resume Camera ({inspectedCam.camera_id.toUpperCase()})</span>
                    </button>
                    {allFeedsStopped && (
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
                        <span>Resume All Feeds</span>
                      </button>
                    )}
                  </div>
                </div>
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
                            {(item.vehicle_brand || item.vehicle_model_name || item.vision_vehicle_type || item.plate_country) && (
                              <div style={{ fontSize: '10px', color: '#93c5fd', marginTop: '3px' }}>
                                {[item.vehicle_brand, item.vehicle_model_name, item.vision_vehicle_type, item.plate_country].filter(Boolean).join(' • ')}
                              </div>
                            )}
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
              const isStreaming = !allFeedsStopped && activeStreams.has(cam.camera_id)
              const pauseGridFeed = !isStreaming || Boolean(inspectedCamId)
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

                  {/* Video Viewport — Freezes on exact video frame & stops capture when paused */}
                  <div
                    className={`video-viewport ${isStreaming ? 'viewport-active' : 'viewport-standby'}`}
                    onClick={() => (isStreaming ? openCameraInspector(cam.camera_id) : toggleStream(cam.camera_id))}
                    style={{ position: 'relative' }}
                    title={isStreaming ? 'Click to expand big live window with real-time vehicle & plate inspector' : 'Click to resume camera video & capture'}
                  >
                    <RealTimeAICanvasPlayer
                      cameraId={cam.camera_id}
                      cameraName={cam.name}
                      showAI={feedMode === 'ai'}
                      events={events}
                      paused={pauseGridFeed}
                      pauseDetection={pauseGridFeed || feedMode !== 'ai'}
                      customVideoSrc={customSrc}
                      highResCapture={false}
                      processingProfile="grid"
                      watchlistSet={watchlistSet}
                      onAlertTriggered={onAlertTriggered}
                      className="cctv-feed-img"
                    />

                    {!isStreaming && (
                      <div
                        onClick={(e) => toggleStream(cam.camera_id, e)}
                        style={{
                          position: 'absolute',
                          inset: 0,
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          justifyContent: 'center',
                          gap: '8px',
                          background: 'rgba(11, 15, 25, 0.62)',
                          backdropFilter: 'blur(2px)',
                          zIndex: 15,
                          cursor: 'pointer',
                        }}
                      >
                        <div
                          style={{
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '6px',
                            padding: '5px 12px',
                            borderRadius: '999px',
                            background: 'rgba(239, 68, 68, 0.25)',
                            border: '1px solid rgba(248, 113, 113, 0.65)',
                            color: '#fecaca',
                            fontSize: '11px',
                            fontWeight: 700,
                          }}
                        >
                          <Pause size={12} />
                          <span>PAUSED • CAPTURE STOPPED</span>
                        </div>
                        <span className="standby-label" style={{ color: '#e2e8f0', fontWeight: 600 }}>
                          Click to resume video &amp; capture
                        </span>
                      </div>
                    )}

                    {isStreaming && (
                      <div className="viewport-hover-hint">
                        <Maximize2 size={15} />
                        <span>Expand Live View &amp; ANPR Inspector</span>
                      </div>
                    )}

                    <div className="feed-status-bar" onClick={e => e.stopPropagation()} style={{ zIndex: 18 }}>
                      <span className="live-indicator">
                        <span className={`dot-live ${!isStreaming ? 'dot-offline' : ''}`} style={!isStreaming ? { background: '#f87171', boxShadow: 'none' } : undefined} />
                        {!isStreaming
                          ? 'PAUSED • NO CAPTURE'
                          : customSrc
                          ? 'PROJECT VIDEO • YOLOv8+OCR'
                          : feedMode === 'ai'
                          ? 'WEBRTC • YOLOv8 HUD'
                          : 'WEBRTC • 60 FPS RAW'}
                      </span>
                      <div className="feed-actions">
                        <button className="btn-feed-action" onClick={(e) => handleSnapshot(cam.camera_id, e)} title="Snapshot">
                          <Download size={11} />
                        </button>
                        <button
                          className={`btn-feed-action ${isStreaming ? 'btn-stop' : ''}`}
                          onClick={(e) => toggleStream(cam.camera_id, e)}
                          title={isStreaming ? 'Pause Video & Stop Frame Capture' : 'Resume Video & Frame Capture'}
                        >
                          {isStreaming ? <Pause size={10} /> : <Play size={10} />}
                        </button>
                      </div>
                    </div>
                  </div>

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
