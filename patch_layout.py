import sys
import re

with open(r'c:\Hackathon\frontend\src\App.jsx', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Replace the entire header block with the new Sidebar + Topbar
header_start = content.find('{/* Unified Minimal Command Header */}')
header_end = content.find('{/* Live Toast Overlay */}')

new_layout = """{/* Enterprise Sidebar */}
      <aside className="enterprise-sidebar">
        <div className="sidebar-brand">
          <div className="brand-logo-wrap">
            <Radio size={20} className="text-cyan" />
          </div>
          <div className="brand-text">
            <div className="brand-title">SENTINEL</div>
            <div className="brand-subtitle">Government Cloud</div>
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

        """

content = content[:header_start] + new_layout + content[header_end:]

# 2. Change `main-viewport` to `enterprise-viewport`
content = content.replace('<main className="main-viewport">', '<main className="enterprise-viewport">')

# 3. Add closing </div> for enterprise-main right before the footer, and remove old footer since we don't need it.
footer_start = content.find('{/* Minimal Footer Status Bar */}')
content = content[:footer_start] + "      </div>\n    </div>\n  )\n}\n\nexport default App"

with open(r'c:\Hackathon\frontend\src\App.jsx', 'w', encoding='utf-8') as f:
    f.write(content)
print("Patched App.jsx")

# Append new styles to App.css
css_append = """
/* ==============================================================================
   ENTERPRISE UI OVERRIDE (SIDEBAR LAYOUT)
   ============================================================================== */
.sentinel-app-root {
  flex-direction: row !important;
}

.enterprise-sidebar {
  width: 260px;
  background: #0f1219;
  border-right: 1px solid #1e2432;
  display: flex;
  flex-direction: column;
  flex-shrink: 0;
  z-index: 200;
}

.sidebar-brand {
  padding: 24px 20px;
  display: flex;
  align-items: center;
  gap: 12px;
  border-bottom: 1px solid #1e2432;
}

.sidebar-brand .brand-title {
  font-size: 18px;
  font-weight: 800;
  letter-spacing: 1px;
  color: #fff;
}

.sidebar-brand .brand-subtitle {
  font-size: 11px;
  color: #94a3b8;
  text-transform: uppercase;
  letter-spacing: 0.5px;
}

.sidebar-nav {
  padding: 20px 12px;
  flex: 1;
  overflow-y: auto;
}

.sidebar-section-title {
  font-size: 11px;
  font-weight: 700;
  color: #475569;
  margin-bottom: 12px;
  padding-left: 12px;
  letter-spacing: 0.5px;
}

.sidebar-btn {
  width: 100%;
  display: flex;
  align-items: center;
  gap: 12px;
  background: transparent;
  color: #cbd5e1;
  border: none;
  padding: 10px 12px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 4px;
  transition: all 0.2s;
}

.sidebar-btn:hover {
  background: #1e293b;
  color: #fff;
}

.sidebar-btn.active {
  background: rgba(37, 99, 235, 0.15);
  color: #60a5fa;
  border-left: 3px solid #3b82f6;
}

.sidebar-badge {
  margin-left: auto;
  background: #334155;
  color: #f8fafc;
  font-size: 11px;
  padding: 2px 6px;
  border-radius: 12px;
  font-weight: 700;
}

.sidebar-badge.danger { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239,68,68,0.5); }
.sidebar-badge.warning { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.5); }

.sidebar-footer {
  padding: 16px 20px;
  border-top: 1px solid #1e2432;
  font-size: 12px;
  color: #10b981;
  font-weight: 600;
  background: rgba(16, 185, 129, 0.05);
}

.enterprise-main {
  flex: 1;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  background: #090a0d;
}

.enterprise-topbar {
  height: 64px;
  background: rgba(15, 18, 25, 0.95);
  border-bottom: 1px solid #1e2432;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0 24px;
  flex-shrink: 0;
}

.page-title {
  font-size: 20px;
  font-weight: 600;
  color: #fff;
  letter-spacing: -0.5px;
}

.enterprise-viewport {
  flex: 1;
  overflow-y: auto;
  overflow-x: hidden;
  position: relative;
}

/* Redesign Video Wall to fill space better without header padding */
.video-wall-container {
  padding: 12px;
}
"""

with open(r'c:\Hackathon\frontend\src\App.css', 'a', encoding='utf-8') as f:
    f.write(css_append)
print("Patched App.css")
