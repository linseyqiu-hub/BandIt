import { useEffect, useRef, useState } from 'react'
import Buddy from './Buddy'
import Notice from './Notice'
import Thinking from './Thinking'

const CRITERIA = [
  ['task_response', 'Task response'],
  ['coherence_cohesion', 'Coherence and cohesion'],
  ['lexical_resource', 'Vocabulary'],
  ['grammatical_range_accuracy', 'Grammar'],
]

export default function ResultPanel({ s }) {
  const panel = useRef(null)

  // When the panel is below the form (phone, or top to bottom), move to it
  // once something happens there. Side by side it is already on the screen.
  const active = !!s.waiting || !!s.scoreNotice
  useEffect(() => {
    if (!active || panel.current.getBoundingClientRect().top < window.innerHeight / 2) return
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    panel.current.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' })
  }, [active])

  return (
    <section ref={panel} className="panel result" aria-label="Your result" aria-live="polite">
      {s.waiting && <Thinking stage={s.waiting} />}
      {s.scoreNotice && <Notice key={s.scoreNotice.title} notice={s.scoreNotice} onRetry={s.submit} />}
      {s.result && !s.waiting && <Score result={s.result} />}
      {s.result && !s.waiting && <Tips s={s} />}
      {!s.waiting && !s.scoreNotice && !s.result && (
        <Empty title="Your score will be here" text="Paste an essay, or try our example." />
      )}
    </section>
  )
}

function Empty({ title, text }) {
  return (
    <div className="empty">
      <Buddy size={92} outline="#b84a00" />
      <h2>{title}</h2>
      <p>{text}</p>
    </div>
  )
}

// Counts up from 0 to the band. Screen readers get only the final number.
function Band({ value }) {
  const [shown, setShown] = useState(() => (
    window.matchMedia('(prefers-reduced-motion: reduce)').matches ? value : 0
  ))
  useEffect(() => {
    if (shown >= value) return
    const timer = setTimeout(() => setShown(Math.min(value, shown + 0.5)), 65)
    return () => clearTimeout(timer)
  }, [shown, value])

  return (
    <div className="band">
      <span aria-hidden="true">{shown.toFixed(1)}</span>
      <span className="sr-only">{value.toFixed(1)}</span>
    </div>
  )
}

function Score({ result }) {
  const { scores, meta } = result
  return (
    <>
      <div className="score">
        <div>
          <strong>Estimated band</strong>
          <Band value={scores.overall} />
        </div>
        <ul className="criteria">
          {CRITERIA.map(([key, label]) => (
            <li key={key}>
              <span>{label}</span><strong>{scores[key].toFixed(1)}</strong>
              <div className="bar" aria-hidden="true">
                <div style={{ width: `${(scores[key] / 9) * 100}%` }} />
              </div>
            </li>
          ))}
        </ul>
      </div>
      {meta.truncated && (
        <p className="small">Your essay is long, so only the first part was scored.</p>
      )}
    </>
  )
}

function Tips({ s }) {
  return (
    <div className="tips">
      <h2>What to work on</h2>
      {s.tips.state === 'loading' && <p className="writing">Writing your tips…</p>}
      {s.tips.state === 'ready' && (
        <>
          <p className="tips-text">{s.tips.text}</p>
          <p className="small">Written by AI. This is an estimate, not an official score.</p>
        </>
      )}
      {s.tips.state === 'failed' && <Notice notice={s.tips.notice} onRetry={s.retryTips} />}
    </div>
  )
}
