import { useSyncExternalStore } from 'react'

// A tiny router for three pages: "/", "/about", "/privacy".
// go() changes the address without loading the page again, so the essay
// that somebody typed is still there when they come back.
const listeners = new Set()
const tell = () => listeners.forEach(listener => listener())

function subscribe(listener) {
  listeners.add(listener)
  window.addEventListener('popstate', listener)      // the browser's back button
  return () => {
    listeners.delete(listener)
    window.removeEventListener('popstate', listener)
  }
}

export function usePath() {
  const path = useSyncExternalStore(subscribe, () => window.location.pathname)
  return path.length > 1 ? path.replace(/\/+$/, '') : path
}

export function go(path) {
  if (path !== window.location.pathname) window.history.pushState(null, '', path)
  tell()
  window.scrollTo(0, 0)
}
