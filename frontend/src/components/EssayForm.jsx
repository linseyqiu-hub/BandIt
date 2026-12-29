import { ESSAY_MAX_WORDS, ESSAY_MIN_WORDS } from '../config'
import { EXAMPLE_ESSAY, EXAMPLE_QUESTION } from '../lib/example'
import { countWords } from '../lib/notices'

const TONES = [['coaching', 'Friendly'], ['strict', 'Strict']]    // [what the API calls it, label]

export default function EssayForm({ s }) {
  function fillExample() {
    s.setQuestion(EXAMPLE_QUESTION)
    s.setEssay(EXAMPLE_ESSAY)
  }

  return (
    <form
      className="panel form" aria-label="Your essay" noValidate
      onSubmit={e => { e.preventDefault(); s.submit() }}
    >
      <div className="field">
        <div className="field-top">
          <label htmlFor="question">Question</label>
          <button type="button" className="text-button" onClick={fillExample}>Try an example</button>
        </div>
        <textarea
          id="question" rows="2" placeholder="Paste the task question"
          value={s.question} onChange={e => s.setQuestion(e.target.value)}
          aria-invalid={!!s.hints.question} aria-describedby="question-hint"
        />
        <p id="question-hint" className="hint" role="status">{s.hints.question}</p>
      </div>

      <div className="field grow">
        <div className="field-top">
          <label htmlFor="essay">Your essay</label>
          <span className="count">
            {countWords(s.essay)} words ({ESSAY_MIN_WORDS} to {ESSAY_MAX_WORDS.toLocaleString('en')})
          </span>
        </div>
        <textarea
          id="essay" className="paper" rows="11" placeholder="Paste or write your essay"
          value={s.essay} onChange={e => s.setEssay(e.target.value)}
          aria-invalid={!!s.hints.essay} aria-describedby="essay-hint"
        />
        <p id="essay-hint" className="hint" role="status">{s.hints.essay}</p>
      </div>

      <div className="form-end">
        <fieldset>
          <legend>Feedback</legend>
          {TONES.map(([value, label]) => (
            <label key={value}>
              <input
                type="radio" name="tone" value={value}
                checked={s.tone === value} onChange={() => s.setTone(value)}
              />
              {label}
            </label>
          ))}
        </fieldset>
        <button type="submit" className="main-button" disabled={s.busy}>
          {s.waiting ? 'Reading…' : 'Score my essay'}
        </button>
      </div>
    </form>
  )
}
