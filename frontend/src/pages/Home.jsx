import { useState } from 'react'
import EssayForm from '../components/EssayForm'
import LayoutSwitch from '../components/LayoutSwitch'
import ResultPanel from '../components/ResultPanel'
import { recall, remember } from '../lib/remember'

export default function Home({ s }) {
  // Read once when the page opens, so the text doesn't change while in use.
  const [returning] = useState(() => recall('visited') === 'yes')
  const [layout, setLayoutState] = useState(() => (recall('layout') === 'stack' ? 'stack' : 'side'))

  function setLayout(next) {
    setLayoutState(next)
    remember('layout', next)
  }

  return (
    <main className="wide home">
      <div className="intro">
        {returning ? (
          <h1 className="again">Another essay?</h1>
        ) : (
          <div>
            <h1>Check your <mark>Task 2 essay</mark></h1>
            <p>Free. You get an estimated IELTS band and a few tips in under a minute.</p>
          </div>
        )}
        <LayoutSwitch layout={layout} setLayout={setLayout} />
      </div>
      <div className={`panels ${layout}`}>
        <EssayForm s={s} />
        <ResultPanel s={s} />
      </div>
    </main>
  )
}
