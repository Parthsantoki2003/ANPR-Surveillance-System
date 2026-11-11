# Sentinel UI/UX Modernization Plan

The current Sentinel interface is a dense, "Single Viewport" tactical dashboard. While effective for a pure command-center operator, it appears cluttered and unprofessional for a broader enterprise or government presentation. 

This plan details how to transition from a monolithic tab-based UI to a **Modern Multi-Page Application (MPA)** using standard enterprise design patterns, without breaking any of the existing AI or backend functionality.

## Phase 1: Architectural Foundation (React Router)
Currently, `App.jsx` manages tabs manually (`activeTab === 'video'`). We will replace this with a proper routing engine to give each module its own dedicated URL and page space.

1.  **Install Router:** Install `react-router-dom` to handle page navigation.
2.  **Create a Global Layout:** Implement a `Layout.jsx` wrapper that contains a professional, collapsible **Sidebar Navigation** and a **Top Header** (for user profile and global notifications).
3.  **Global State Preservation:** Move the background polling (`fetchCameras`, `fetchAlertHistory`) and WebRTC alert notifications into a top-level **React Context Provider**. This ensures that if an operator is on the "Registry" page, they still receive a popup notification if a stolen vehicle is detected on the "Video Wall".

## Phase 2: Page Extraction & Redesign
We will extract the dense components from `App.jsx` and rebuild them as clean, spacious standalone pages.

### 1. `/dashboard` (The Video Wall)
*   **Focus:** Purely dedicated to live video streaming.
*   **Design:** Remove sidebars and search bars from this view. The Video Wall will utilize 100% of the screen width for maximum visibility of the 30 camera feeds. 

### 2. `/alerts` (Threat Management Center)
*   **Focus:** Combines the `AlertPanel` and `WatchlistManager`.
*   **Design:** A professional data-grid layout (similar to AWS or Azure portals). Split the page into two spacious sections: Active Threats (SSE Alerts) and Watchlist Configuration.

### 3. `/map` (GIS Intelligence)
*   **Focus:** Full-screen geographic tracking.
*   **Design:** The `GISMap` becomes a dedicated full-screen page with floating control cards for filtering vehicle types or specific threat levels.

### 4. `/registry` (Model 1: Onboarding)
*   **Focus:** `CameraRegistry.jsx`
*   **Design:** A clean, wizard-like interface for bulk uploading CSVs. Includes progress bars, drag-and-drop zones, and clear typography for onboarding documentation.

### 5. `/health` (System Diagnostics & Reporting)
*   **Focus:** `SystemHealth.jsx`
*   **Design:** A rich analytics dashboard with charts (e.g., using Recharts) showing camera uptime, gap analysis visuals, and the CSV Export buttons placed prominently in a dedicated "Reports" panel.

## Phase 3: Professional Styling & Theming
To make the application look like a premium enterprise software suite:

1.  **Color Palette Shift:** Move away from the purely dark "hacker-style" colors. Implement a polished **Light Mode / Dark Mode** toggle featuring softer slate grays, clean whites, and distinct accent colors (e.g., Indigo for primary actions, Emerald for success/online, Rose for threats).
2.  **Component Library:** Introduce a lightweight UI library (like Shadcn/ui or Headless UI) for highly polished dropdowns, modals, and tooltips rather than raw HTML buttons.
3.  **Typography:** Upgrade the fonts to Inter or Roboto for maximum legibility in data-dense tables.

## Execution Strategy
To ensure **zero downtime** and **no broken functionality**:
1.  We will first create the `GlobalStateContext` to decouple data from `App.jsx`.
2.  We will wrap the existing app in `react-router-dom` and move the current components into routes ONE by ONE.
3.  Once the routing is stable, we will redesign the CSS and layout of each individual page.
