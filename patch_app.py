import sys

with open(r'c:\Hackathon\frontend\src\App.jsx', 'r', encoding='utf-8') as f:
    content = f.read()

target = """              <ListFilter size={14} />
              <span>Watchlist</span>
              {watchlist.length > 0 && <span className="tab-count">{watchlist.length}</span>}
            </button>
          </nav>"""

replacement = """              <ListFilter size={14} />
              <span>Watchlist</span>
              {watchlist.length > 0 && <span className="tab-count">{watchlist.length}</span>}
            </button>

            <button
              className={`tab-btn ${activeTab === 'registry' ? 'active' : ''}`}
              onClick={() => setActiveTab('registry')}
            >
              <FileSpreadsheet size={14} />
              <span>Registry</span>
            </button>

            <button
              className={`tab-btn ${activeTab === 'health' ? 'active' : ''}`}
              onClick={() => setActiveTab('health')}
            >
              <Cpu size={14} />
              <span>Health</span>
            </button>
          </nav>"""

# Also need to import CameraRegistry and SystemHealth and render them
content = content.replace("import WatchlistManager from './components/WatchlistManager'", 
"""import WatchlistManager from './components/WatchlistManager'
import CameraRegistry from './components/CameraRegistry'
import SystemHealth from './components/SystemHealth'""")

render_target = """        {activeTab === 'watchlist' && (
          <WatchlistManager onWatchlistUpdated={fetchWatchlist} />
        )}
      </main>"""

render_replacement = """        {activeTab === 'watchlist' && (
          <WatchlistManager onWatchlistUpdated={fetchWatchlist} />
        )}

        {activeTab === 'registry' && (
          <CameraRegistry />
        )}

        {activeTab === 'health' && (
          <SystemHealth />
        )}
      </main>"""

content = content.replace(target, replacement)
content = content.replace(render_target, render_replacement)

with open(r'c:\Hackathon\frontend\src\App.jsx', 'w', encoding='utf-8') as f:
    f.write(content)
print("Done")
