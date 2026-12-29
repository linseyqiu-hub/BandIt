import { useEffect, useState } from 'react'

// What Buddy says while we wait. The first list runs during /score, the second
// during /feedback, so "similar essays" starts only when the score is really
// there. Inside a list the time is a guess. The last line stays: going back to
// the first one would look stuck.
const LINES = {
  score: ['Reading your essay', 'Analysing your answer'],
  tips: ['Looking at similar essays', 'Thinking about your tips', 'Writing your tips'],
}
const LINE_MS = { score: 1500, tips: 2300 }

// The parent gives it key={stage}, so each stage starts at its first line.
function Line({ stage }) {
  const [i, setI] = useState(0)
  const isLast = i === LINES[stage].length - 1

  useEffect(() => {
    if (isLast) return
    const timer = setTimeout(() => setI(i + 1), LINE_MS[stage])
    return () => clearTimeout(timer)
  }, [i, isLast, stage])

  return <h2 key={i} className="slide-up">{LINES[stage][i]}</h2>
}

// Buddy reads a sheet of paper and marks the lines. The movement is in index.css.
export default function Thinking({ stage }) {
  return (
    <div className="empty thinking">
      <svg width="250" height="170" viewBox="0 0 250 170" aria-hidden="true">
        <rect x="92" y="14" width="142" height="142" rx="6" fill="#fff" stroke="#f0d3b3" strokeWidth="1.500" />
        <g fill="#ffb55e">
          <rect className="marker" x="106" y="32" width="112" height="13" />
          <rect className="marker" x="106" y="56" width="88" height="13" />
          <rect className="marker" x="106" y="80" width="104" height="13" />
          <rect className="marker" x="106" y="104" width="70" height="13" />
        </g>
        <path d="M108 39h108M108 63h84M108 87h100M108 111h66M108 135h92" stroke="#ab8761" strokeWidth="3" strokeLinecap="round" />
        <g className="nod">
          <g transform="translate(8 62) scale(2.700)">
            <path d="M7 1h20a6 6 0 0 1 6 6v12a6 6 0 0 1-6 6H15l-8 6v-6a6 6 0 0 1-6-6V7a6 6 0 0 1 6-6z" fill="#fff" stroke="#b84a00" />
            <g className="eyes" fill="#2b2118">
              <circle cx="13" cy="11" r="1.900" /><circle cx="23" cy="11" r="1.900" />
            </g>
            <path d="M12 16.500c1.500 2.200 3.300 3.100 5.500 3.100s4-.9 5.500-3.100" fill="none" stroke="#d9560b" strokeWidth="2" strokeLinecap="round" />
          </g>
        </g>
      </svg>
      <Line key={stage} stage={stage} />
      <div className="dots" aria-hidden="true"><i /><i /><i /></div>
    </div>
  )
}
