import re
with open(r'c:\Hackathon\frontend\src\components\VideoWall.jsx', 'r', encoding='utf-8') as f:
    code = f.read()

replacement = '''                  <button className="btn-modal-action" onClick={() => handleSaveSettings('custom')}>
                    <Check size={13} /> Connect Global Custom Feed
                  </button>

                  <div className="form-group" style={{ marginTop: '20px', borderTop: '1px solid rgba(255,255,255,0.1)', paddingTop: '20px' }}>
                    <label>Per-Camera Custom Video File (Override for Simulation)</label>
                    <p style={{ fontSize: '11px', color: '#888', marginBottom: '8px' }}>Assign a unique local .mp4 video feed to a specific camera ID.</p>
                    <div style={{ display: 'flex', gap: '8px' }}>
                      <select id="camOverrideSelect" className="form-input" style={{ width: '120px' }}>
                        {cameras.map(c => <option key={c.id} value={c.id}>{c.id}</option>)}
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
                  </div>'''

code = code.replace('''                  <button className="btn-modal-action" onClick={() => handleSaveSettings('custom')}>
                    <Check size={13} /> Connect
                  </button>''', replacement)

with open(r'c:\Hackathon\frontend\src\components\VideoWall.jsx', 'w', encoding='utf-8') as f:
    f.write(code)
print('UI Patched successfully')
