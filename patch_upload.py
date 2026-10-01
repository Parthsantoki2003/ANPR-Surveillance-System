import sys

with open(r'c:\Hackathon\backend\main.py', 'a', encoding='utf-8') as f:
    f.write('''

from fastapi import UploadFile, File
import shutil
import os

@app.post("/api/settings/upload-custom-feed", tags=["Settings"])
async def upload_custom_feed(file: UploadFile = File(...)):
    import os
    os.makedirs("backend/assets", exist_ok=True)
    file_location = f"backend/assets/{file.filename}"
    with open(file_location, "wb") as buffer:
        import shutil
        shutil.copyfileobj(file.file, buffer)
    
    from utils.video_streamer import STREAM_CONFIG, _STREAMER_HUB
    STREAM_CONFIG["custom_rtsp_url"] = file_location
    os.environ["CUSTOM_RTSP_URL"] = file_location
    
    return {"status": "success", "file_path": file_location}

@app.post("/api/settings/cameras/{camera_id}/upload-custom-feed", tags=["Settings"])
async def upload_camera_custom_feed(camera_id: str, file: UploadFile = File(...)):
    import os
    os.makedirs("backend/assets", exist_ok=True)
    file_location = f"backend/assets/{camera_id}_{file.filename}"
    with open(file_location, "wb") as buffer:
        import shutil
        shutil.copyfileobj(file.file, buffer)
    
    from utils.video_streamer import _STREAMER_HUB
    os.environ[f"CUSTOM_RTSP_URL_{camera_id.upper()}"] = file_location
    
    worker = _STREAMER_HUB.get_worker(camera_id)
    if worker:
        worker.force_reopen = True
        
    return {"status": "success", "file_path": file_location}
''')
print('Added upload endpoints')
