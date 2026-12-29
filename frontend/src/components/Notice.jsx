import { useEffect, useState } from 'react'

// A calm message when something didn't work. With waitS, the button counts
// down first. The parent gives it a new `key` for every new notice, so the
// countdown always starts fresh.
export default function Notice({ notice, onRetry }) {
  const [left, setLeft] = useState(notice.waitS ?? 0)

  useEffect(() => {
    if (left <= 0) return
    const timer = setTimeout(() => setLeft(left - 1), 1000)
    return () => clearTimeout(timer)
  }, [left])

  return (
    <div className="notice">
      <div>
        <strong>{notice.title}</strong>
        <p>{notice.text}</p>
      </div>
      {notice.retry && (
        <button type="button" onClick={onRetry} disabled={left > 0}>
          {left > 0 ? `Try again in ${left} s` : 'Try again'}
        </button>
      )}
    </div>
  )
}
