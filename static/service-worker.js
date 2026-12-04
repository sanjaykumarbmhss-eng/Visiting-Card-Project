/* SmartBiz Service Worker: network-first for local static assets. Never caches API responses or private images. */

const CACHE_NAME = "smartbiz-static-v3";
const STATIC_ASSETS = [
  "/static/vendor/bootstrap/bootstrap.min.css",
  "/static/vendor/bootstrap/bootstrap.bundle.min.js",
  "/static/vendor/bootstrap-icons/bootstrap-icons.min.css",
  "/static/vendor/lucide/lucide.min.js",
  "/static/vendor/chartjs/chart.umd.min.js",
  "/static/css/style.css",
  "/static/js/app.js",
  "/static/js/scanner.js",
  "/static/manifest.json",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys
          .filter((key) => key !== CACHE_NAME)
          .map((key) => caches.delete(key))
      )
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") {
    return;
  }

  const url = new URL(req.url);

  // Only cache same-origin /static/ assets; never cache API, HTML pages, or private images
  if (url.origin !== self.location.origin || !url.pathname.startsWith("/static/")) {
    return;
  }

  // Network-first so UI updates always appear immediately, with offline cache fallback
  event.respondWith(
    fetch(req)
      .then((networkResp) => {
        if (networkResp && networkResp.status === 200) {
          const clone = networkResp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
        }
        return networkResp;
      })
      .catch(() => caches.match(req))
  );
});
