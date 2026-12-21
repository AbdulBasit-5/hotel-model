// Runtime configuration for the dashboard.
// Empty by default: on GitHub Pages the dashboard runs in static research mode.
// The Docker image replaces this file with { apiUrl: window.location.origin },
// so the live simulator talks to the pure PHP API through Nginx.
window.__APP_CONFIG__ = window.__APP_CONFIG__ || {};
