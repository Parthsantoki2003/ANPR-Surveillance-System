import re
with open(r'c:\Hackathon\frontend\src\components\GISMap.jsx', 'r', encoding='utf-8') as f:
    code = f.read()

pattern = re.compile(r'<div className="map-provider-select">.*?</div>', re.DOTALL)
replacement = '<div className="map-provider-select">\n          <button className="btn-map-tab active">\n            🌐 OpenStreetMap\n          </button>\n        </div>'

code = re.sub(pattern, replacement, code)
code = code.replace("const [provider, setProvider] = useState('carto_dark')", "const [provider, setProvider] = useState('osm')")

with open(r'c:\Hackathon\frontend\src\components\GISMap.jsx', 'w', encoding='utf-8') as f:
    f.write(code)
print('Map providers removed successfully')
