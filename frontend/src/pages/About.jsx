import Buddy from '../components/Buddy'
import Link from '../components/Link'

export default function About() {
  return (
    <main className="text-page">
      <Buddy size={104} fill="#ffeeda" outline="#b84a00" />
      <div>
        <h1>Hi, I'm your <mark>Essay Buddy</mark></h1>
        <p>I read IELTS Task 2 essays. Paste yours, and I'll estimate your band and tell you what to work on.</p>

        <h2>Why not just ask a chatbot?</h2>
        <p>
          You can! But a chatbot knows a little about everything. I only do one thing: Task&nbsp;2.
          I was trained on essays that examiners had already scored.
        </p>
        <p>
          I also don't change my mind. Ask a chatbot twice and you may get two different scores.
          Give me the same essay and you get the same score, so when your number moves, it's
          because your essay changed.
        </p>
        <p>
          Then I work the way an examiner does. I go through the four IELTS criteria one by one:
          your answer, your structure, your vocabulary and your grammar. Before I write, I look at
          feedback on similar essays. And my tips are about the sentences you wrote, not advice
          that fits everyone.
        </p>
        <p>Want it gentle or tough? You choose.</p>
        <p>
          Use me to practise and get better. A real examiner may see things differently, and
          that's fine. That's what practice is for.
        </p>
        <Link to="/" className="main-button">Check an essay</Link>
      </div>
    </main>
  )
}
