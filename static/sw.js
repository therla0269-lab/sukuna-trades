/* Shows push alerts from the signal watcher, caches the app shell, and opens the app when tapped.

   The shell is network-first on purpose. Cache-first with a fixed cache name meant a
   phone kept running whatever build it saw the first time, so fixes never reached it
   (a broken chart stayed broken until the site data was cleared by hand). The cache
   is still there for offline use, just never in front of a live network. */
const CACHE = "kronos-v4";
const SHELL = ["/", "/static/index.html", "/static/manifest.json", "/static/icon.svg"];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE).then(cache => cache.addAll(SHELL)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", event => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  // Only same-origin app files; API calls always go straight to the network.
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return;
  event.respondWith(
    fetch(req).then(resp => {
      if (resp && resp.status === 200) {
        const copy = resp.clone();
        caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {});
      }
      return resp;
    }).catch(() => caches.match(req))
  );
});

self.addEventListener("push", event => {
  let data = {};
  try {
    data = event.data ? event.data.json() : {};
  } catch (err) {
    data = { title: "New signal", body: event.data ? event.data.text() : "" };
  }
  const title = data.title || "New signal";
  const options = {
    body: data.body || "Open the app to see the details.",
    icon: "/static/icons/icon-192.png",
    badge: "/static/icons/icon-192.png",
    tag: data.tag || "kronos-signal",
    renotify: true,
    data: { url: data.url || "/" }
  };
  event.waitUntil(self.registration.showNotification(title, options));
});

self.addEventListener("notificationclick", event => {
  event.notification.close();
  const url = (event.notification.data && event.notification.data.url) || "/";
  event.waitUntil(
    (async () => {
      const windows = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
      for (const client of windows) {
        if (client.url.startsWith(self.location.origin)) {
          await client.focus();
          if (client.navigate) return client.navigate(url);
          return undefined;
        }
      }
      return self.clients.openWindow(url);
    })()
  );
});
