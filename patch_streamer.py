import re

with open(r'c:\Hackathon\backend\utils\video_streamer.py', 'r', encoding='utf-8') as f:
    code = f.read()

# 1. Relax the strict plate requirement so vehicles always show up as CAPTURED if OCR fails.
code = re.sub(r'if not decoded_plate or len\(decoded_plate\.strip\(\)\) < 2:\s+return', 'pass', code)

# 2. Increase OCR retries from 2 to 10.
code = code.replace('state.get("attempts", 0) == 1', 'state.get("attempts", 0) < 5')
code = code.replace('state.get("attempts", 0) >= 2', 'state.get("attempts", 0) >= 10')

with open(r'c:\Hackathon\backend\utils\video_streamer.py', 'w', encoding='utf-8') as f:
    f.write(code)

print("Patch applied.")
