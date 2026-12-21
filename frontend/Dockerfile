# Stage 1: build the Angular dashboard
FROM node:22-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npx ng build --configuration production

# Stage 2: serve it with Nginx and proxy /api to the PHP backend container
FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist/frontend/browser /usr/share/nginx/html
# Point the dashboard at the API on this same address (Nginx forwards /api to the backend).
# On GitHub Pages app-config.js stays empty, so the dashboard runs in static mode there.
RUN echo 'window.__APP_CONFIG__ = { apiUrl: window.location.origin };' > /usr/share/nginx/html/app-config.js
EXPOSE 80
