import re
with open(r'c:\Hackathon\backend\utils\video_streamer.py', 'r', encoding='utf-8') as f:
    code = f.read()

pattern = re.compile(r'        mode = STREAM_CONFIG\.get\("mode", "sentinel"\)\s*if mode == "custom" and STREAM_CONFIG\.get\("custom_rtsp_url"\):\s*try:\s*with _FFMPEG_OPEN_LOCK:\s*cap = cv2\.VideoCapture\(STREAM_CONFIG\["custom_rtsp_url"\], cv2\.CAP_FFMPEG\)\s*if cap and cap\.isOpened\(\):\s*cap\.set\(cv2\.CAP_PROP_BUFFERSIZE, 1\)\s*ret, f = cap\.read\(\)\s*if ret and f is not None:\s*return cap, f".*? CUSTOM RTSP \| \{self\.camera_id\.upper\(\)\}", True\s*except Exception as ex:\s*logger\.debug\(f"Custom RTSP connect error: \{ex\}"\)')

replacement = '''        mode = STREAM_CONFIG.get("mode", "sentinel")
        cam_custom_url = os.getenv(f"CUSTOM_RTSP_URL_{self.camera_id.upper()}") or STREAM_CONFIG.get("custom_rtsp_url")
        if mode == "custom" and cam_custom_url:
            try:
                with _FFMPEG_OPEN_LOCK:
                    cap = cv2.VideoCapture(cam_custom_url, cv2.CAP_FFMPEG)
                if cap and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, f = cap.read()
                    if ret and f is not None:
                        return cap, f"📡 CUSTOM FEED | {self.camera_id.upper()}", True
            except Exception as ex:
                logger.debug(f"Custom Feed connect error for {self.camera_id}: {ex}")'''

code = re.sub(pattern, replacement, code)

with open(r'c:\Hackathon\backend\utils\video_streamer.py', 'w', encoding='utf-8') as f:
    f.write(code)
print('Patched custom RTSP logic')
