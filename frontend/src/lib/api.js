import { API_BASE } from '../config'

// Every failed request ends up as one of these. `code` says what happened,
// `waitS` is how many seconds the API asks us to wait (0 = it didn't say).
export class ApiError extends Error {
  constructor(code, waitS = 0) {
    super(code)
    this.code = code
    this.waitS = waitS
  }
}

export async function post(path, body, timeoutS) {
  let res
  let data
  try {
    res = await fetch(API_BASE + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutS * 1000),
    })
    data = await res.json()
  } catch {
    // No answer, too slow, or an answer that isn't from our API (Caddy sends
    // an empty 502 when the API is down). For the user it is all the same.
    throw new ApiError('OFFLINE')
  }
  if (res.ok) return data

  // The API sends {detail: {code, message}}. Older errors send only a string.
  const detail = data?.detail
  const code = detail?.code ?? (typeof detail === 'string' ? detail : 'UNKNOWN')
  throw new ApiError(code, Number(res.headers.get('Retry-After')) || 0)
}
