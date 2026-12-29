// Where the API is.
// Laptop (npm run dev): "/api", and Vite passes it on to localhost:8000.
// Launch (npm run build): the real server.
export const API_BASE = import.meta.env.PROD ? 'https://api.essay-buddy.me' : '/api'

// Shown on the Privacy page. Empty = the "Questions?" part is hidden.
export const CONTACT_EMAIL = ''

// The same limits as the API (src/core/constants.py). The API checks again.
export const QUESTION_MIN_CHARS = 10     // must be MORE than this
export const ESSAY_MIN_WORDS = 50
export const ESSAY_MAX_WORDS = 1200
