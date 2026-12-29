import { useState } from 'react'
import { post } from '../lib/api'
import { essayHint, noticeFor, questionHint } from '../lib/notices'
import { remember } from '../lib/remember'

// A little longer than the API's own limits, so the API answers first:
// /score waits up to 13 s in line, /feedback up to 120 s for Claude.
const SCORE_TIMEOUT_S = 40
const TIPS_TIMEOUT_S = 130

// The score and the tips appear together. But if Claude is slow, don't hold
// back a score that is ready: show it this long after the click.
const SHOW_SCORE_AFTER_MS = 25_000

// Everything about one essay: the text, the score, the tips and what went wrong.
//
//   submit()     check the text -> /score -> /feedback -> show both together
//   retryTips()  only /feedback again, for the essay that has the score
export function useScoring() {
  const [question, setQuestion] = useState('')
  const [essay, setEssay] = useState('')
  const [tone, setTone] = useState('coaching')

  const [hints, setHints] = useState({})              // {question, essay}: under the boxes
  const [waiting, setWaiting] = useState(null)        // 'score' | 'tips' | null: the big animation
  const [result, setResult] = useState(null)          // {question, essay, scores, meta}
  const [scoreNotice, setScoreNotice] = useState(null)
  const [tips, setTips] = useState({ state: 'none' }) // none | loading | ready | failed

  const busy = waiting !== null || tips.state === 'loading'

  async function loadTips(scored, withTone) {
    setTips({ state: 'loading' })
    try {
      const data = await post('/feedback', {
        question: scored.question,
        essay: scored.essay,
        scores: scored.scores,
        tone: withTone,
      }, TIPS_TIMEOUT_S)
      setTips({ state: 'ready', text: data.feedback })
    } catch (error) {
      setTips({ state: 'failed', notice: noticeFor(error, 'tips') })
    }
  }

  async function submit() {
    if (busy) return
    const found = { question: questionHint(question), essay: essayHint(essay) }
    setHints(found)
    if (found.question || found.essay) return

    const clickedAt = Date.now()
    setWaiting('score')
    setScoreNotice(null)
    setResult(null)
    setTips({ state: 'none' })

    let scored
    try {
      const data = await post('/score', { question, essay }, SCORE_TIMEOUT_S)
      // Keep the exact text that was scored: the user may edit the box
      // before the tips arrive.
      scored = { question, essay, scores: data.scores, meta: data.meta }
      setResult(scored)
      remember('visited', 'yes')
    } catch (error) {
      setScoreNotice(noticeFor(error, 'score'))
      setWaiting(null)
      return
    }

    setWaiting('tips')
    const slow = setTimeout(() => setWaiting(null), SHOW_SCORE_AFTER_MS - (Date.now() - clickedAt))
    await loadTips(scored, tone)       // never throws: a failure becomes a notice
    clearTimeout(slow)
    setWaiting(null)
  }

  return {
    question, essay, tone, hints, waiting, busy, result, scoreNotice, tips,
    setTone,
    // A hint disappears as soon as the user types in that box.
    setQuestion(text) { setQuestion(text); setHints(h => ({ ...h, question: null })) },
    setEssay(text) { setEssay(text); setHints(h => ({ ...h, essay: null })) },
    submit,
    retryTips: () => { if (!busy) loadTips(result, tone) },
  }
}
