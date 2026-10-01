import re
with open(r'c:\Hackathon\frontend\src\components\VideoWall.jsx', 'r', encoding='utf-8') as f:
    code = f.read()

pattern = re.compile(r'<div className="form-group">\s*<label>Google Gemini API Key.*?</button>', re.DOTALL)
replacement = '<button className="btn-modal-action" onClick={() => handleSaveSettings(\'sentinel\')} style={{ marginTop: \'16px\' }}>\n<Check size={13} /> Save ANPR Engine &amp; .env Config\n</button>'

code = re.sub(pattern, replacement, code)

with open(r'c:\Hackathon\frontend\src\components\VideoWall.jsx', 'w', encoding='utf-8') as f:
    f.write(code)
print('Removed successfully')
