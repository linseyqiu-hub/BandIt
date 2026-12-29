// Small things the browser remembers for this person. Nothing goes to our server.
// A browser may block this (private mode), so it must never break the page.
const PREFIX = 'essay-buddy:'

export function recall(name) {
  try {
    return localStorage.getItem(PREFIX + name)
  } catch {
    return null
  }
}

export function remember(name, value) {
  try {
    localStorage.setItem(PREFIX + name, value)
  } catch {
    // Not remembered. The page still works.
  }
}
