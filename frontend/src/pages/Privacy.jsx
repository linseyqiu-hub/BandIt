import { CONTACT_EMAIL } from '../config'

// Every sentence here must stay true. Check it again when one of these changes:
// what the API logs, how long the logs are kept, or who writes the tips.
export default function Privacy() {
  return (
    <main className="text-page">
      <div>
        <h1>Privacy</h1>

        <h2>What happens to your essay</h2>
        <p>
          To give you a score, my own model reads your essay. To write your tips, your question,
          essay and scores are sent to Claude, an AI made by Anthropic.
        </p>
        <p>
          I don't save your essay, and I don't write it in my logs. Anthropic usually deletes it
          within 30 days and doesn't train its models with it.
        </p>

        <h2>What I do keep</h2>
        <p>
          For 30 days: the time of your visit, how many words you wrote, your scores, and a
          scrambled code made from your internet address. I use it to stop abuse and fix problems.
          I never store the address itself.
        </p>

        <h2>In your browser</h2>
        <p>
          Your browser remembers which page layout you like and that you've been here before. No
          accounts, no ads, no tracking.
        </p>

        <h2>Good to know</h2>
        <p>
          Please don't put your name or other private details in your essay. I'm for practice: my
          scores are estimates, not official results, and I'm not connected to IELTS.
        </p>

        {CONTACT_EMAIL && (
          <>
            <h2>Questions?</h2>
            <p>Write to <a href={`mailto:${CONTACT_EMAIL}`}>{CONTACT_EMAIL}</a>.</p>
          </>
        )}
      </div>
    </main>
  )
}
