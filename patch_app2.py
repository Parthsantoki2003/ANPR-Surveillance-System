import sys

with open(r'c:\Hackathon\frontend\src\App.jsx', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Imports
content = content.replace("import WatchlistManager from './components/WatchlistManager'", 
"""import WatchlistManager from './components/WatchlistManager'
import CameraRegistry from './components/CameraRegistry'
import SystemHealth from './components/SystemHealth'""")

# 2. Main structure: replace the header and main/footer layout.
header_start = content.find('{/* Unified Minimal Command Header */}')
header_end = content.find('{/* Main Viewport */}')

if header_start != -1 and header_end != -1:
    new_layout = """{/* Enterprise Sidebar */}
      <aside className="enterprise-sidebar">
        <div className="sidebar-brand">
          <div className="brand-logo-wrap">
            <Radio size={20} className="text-cyan" />
          </div>
          <div className="brand-text">
            <div className="brand-title">SENTINEL</div>
            <div className="brand-subtitle">Gov Dashboard</div>
          </div>
        </div>

        <nav className="sidebar-nav">
          <p className="sidebar-section-title">LIVE SURVEILLANCE</p>
          <button className={`sidebar-btn ${activeTab === 'video' ? 'active' : ''}`} onClick={() => setActiveTab('video')}>
            <Video size={18} /><span>Video Wall</span>
            <span className="sidebar-badge">{cameras.length}</span>
          </button>
          <button className={`sidebar-btn ${activeTab === 'map' ? 'active' : ''}`} onClick={() => setActiveTab('map')}>
            <MapPin size={18} /><span>GIS Tracking</span>
            {selectedVehicle && <span className="tab-pill" style={{marginLeft:'auto', fontSize:'10px'}}>{selectedVehicle.plate}</span>}
          </button>
          
          <p className="sidebar-section-title" style={{marginTop: '24px'}}>THREAT INTELLIGENCE</p>
          <button className={`sidebar-btn ${activeTab === 'alerts' ? 'active' : ''}`} onClick={() => setActiveTab('alerts')}>
            <ShieldAlert size={18} /><span>Active Threats</span>
            {alerts.length > 0 && <span className="sidebar-badge danger">{alerts.length}</span>}
          </button>
          <button className={`sidebar-btn ${activeTab === 'watchlist' ? 'active' : ''}`} onClick={() => setActiveTab('watchlist')}>
            <ListFilter size={18} /><span>Watchlist</span>
            {watchlist.length > 0 && <span className="sidebar-badge warning">{watchlist.length}</span>}
          </button>
          <button className={`sidebar-btn ${activeTab === 'search' ? 'active' : ''}`} onClick={() => setActiveTab('search')}>
            <Search size={18} /><span>Vehicle Search</span>
          </button>

          <p className="sidebar-section-title" style={{marginTop: '24px'}}>ADMINISTRATION (MODEL 1)</p>
          <button className={`sidebar-btn ${activeTab === 'registry' ? 'active' : ''}`} onClick={() => setActiveTab('registry')}>
            <FileSpreadsheet size={18} /><span>Camera Registry</span>
          </button>
          <button className={`sidebar-btn ${activeTab === 'health' ? 'active' : ''}`} onClick={() => setActiveTab('health')}>
            <Cpu size={18} /><span>System Health</span>
          </button>
        </nav>
        
        <div className="sidebar-footer">
          <div className="status-indicator">
            <span className="status-live-pulse"></span> SYSTEM ONLINE
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="enterprise-main">
        {/* Top Header */}
        <header className="enterprise-topbar">
           <div className="topbar-left">
             <h1 className="page-title">{activeTab === 'video' ? 'Live Video Wall' : activeTab === 'map' ? 'GIS Tracking' : activeTab === 'alerts' ? 'Active Threats' : activeTab === 'watchlist' ? 'Watchlist Manager' : activeTab === 'search' ? 'Vehicle Search' : activeTab === 'registry' ? 'Camera Registry' : 'System Health'}</h1>
           </div>
           
           <div className="topbar-right telemetry-bar">
             <div className="telemetry-stat">
               <span className="stat-label">NODES</span>
               <span className="stat-val">{cameras.length}</span>
             </div>
             <div className="telemetry-divider" />
             <div className="telemetry-stat">
               <span className="stat-label">OCR LOGS</span>
               <span className="stat-val text-cyan">{events.length}</span>
             </div>
             <div className="telemetry-divider" />
             <div className="telemetry-stat">
               <span className="stat-label">HITS</span>
               <span className="stat-val text-red">{alerts.length}</span>
             </div>
             <div className="telemetry-divider" />
             <div className="telemetry-stat">
               <span className="stat-label">TIME</span>
               <span className="stat-val" style={{fontFamily: 'monospace'}}>{clock}</span>
             </div>
           </div>
        </header>
        
        {/* Live Toast Overlay */}
"""
    content = content[:header_start] + new_layout + content[header_end:]

content = content.replace('<main className="main-viewport">', '<main className="enterprise-viewport">')

# 3. Add components to the render logic
render_target = """        {activeTab === 'watchlist' && (
          <WatchlistManager onWatchlistUpdated={() => { fetchWatchlist(); fetchAlertHistory() }} />
        )}
      </main>"""

render_replacement = """        {activeTab === 'watchlist' && (
          <WatchlistManager onWatchlistUpdated={() => { fetchWatchlist(); fetchAlertHistory() }} />
        )}

        {activeTab === 'registry' && (
          <CameraRegistry />
        )}

        {activeTab === 'health' && (
          <SystemHealth />
        )}
      </main>"""

content = content.replace(render_target, render_replacement)

# 4. Remove the footer
footer_start = content.find('{/* Minimal Footer Status Bar */}')
if footer_start != -1:
    content = content[:footer_start] + "      </div>\n    </div>\n  )\n}\n\nexport default App"

with open(r'c:\Hackathon\frontend\src\App.jsx', 'w', encoding='utf-8') as f:
    f.write(content)
print("Done")
