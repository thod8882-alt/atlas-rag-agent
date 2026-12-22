'use strict';
// Caches only the app shell: the page, its script, styles, icons and manifest.
// API responses, documents, chats and answers are never stored here.
// Only caches named atlas-shell-* belong to Atlas. Other caches at this origin are left alone.
const PREFIX = 'atlas-shell-';
const CACHE = PREFIX + 'v1';
const SHELL = new Set(['/', '/manifest.webmanifest', '/static/app.js', '/static/style.css',
  '/static/icon.svg', '/static/icon-192.png', '/static/icon-512.png']);

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith(PREFIX) && name !== CACHE) await caches.delete(name);
    }
    await self.clients.claim();
  })());
});

async function remember(request, response) {
  if (!response.ok || response.type !== 'basic') return;
  const cache = await caches.open(CACHE);
  const path = new URL(request.url).pathname;
  // Keep one copy per file: drop older versions of the same path.
  for (const old of await cache.keys()) if (new URL(old.url).pathname === path) await cache.delete(old);
  await cache.put(request, response);
}

self.addEventListener('fetch', event => {
  const { request } = event;
  const url = new URL(request.url);
  if (request.method !== 'GET' || url.origin !== location.origin || !SHELL.has(url.pathname)) return;
  if (url.pathname === '/' && url.search) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    // A versioned asset never changes, so the cached copy is exact.
    if (url.searchParams.has('v')) {
      const hit = await cache.match(request);
      if (hit) return hit;
    }
    // Everything else: the network first, the cached shell only when the server is down.
    try {
      const response = await fetch(request);
      event.waitUntil(remember(request, response.clone()));
      return response;
    } catch (err) {
      const hit = await cache.match(request) || await cache.match(request, { ignoreSearch: true });
      if (hit) return hit;
      throw err;
    }
  })());
});
