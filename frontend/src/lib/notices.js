import { ESSAY_MAX_WORDS, ESSAY_MIN_WORDS, QUESTION_MIN_CHARS } from '../config'

export function countWords(text) {
  const t = text.trim()
  return t ? t.split(/\s+/).length : 0
}

// Hints under the boxes. null = the text is fine.
export function questionHint(question) {
  if (!question.trim()) return 'Please paste the question too.'
  if (question.trim().length <= QUESTION_MIN_CHARS) return 'Please paste the whole question.'
  return null
}

export function essayHint(essay) {
  const words = countWords(essay)
  if (words === 0) return 'Your essay is still empty.'
  if (words < ESSAY_MIN_WORDS) return `Too short. Add ${plural(ESSAY_MIN_WORDS - words, 'more word')}.`
  if (words > ESSAY_MAX_WORDS) return `Too long. Remove ${plural(words - ESSAY_MAX_WORDS, 'word')}.`
  return null
}

function plural(n, what) {
  return `${n} ${what}${n === 1 ? '' : 's'}`
}

// What we tell the user for each error code. `about` = 'score' or 'tips'.
// retry: false = trying again now can't help, so there is no button.
export function noticeFor(error, about) {
  switch (error.code) {
    case 'RATE_LIMITED':
      return { title: 'That was fast', text: 'Please wait a moment.', retry: true, waitS: error.waitS }
    case 'DAILY_LIMIT':
      return {
        title: "You've used today's tips",
        text: 'You get new ones tomorrow. You can still get scores.',
        retry: false,
      }
    case 'SCORE_BUSY':
      return { title: 'A lot of essays right now', text: 'Please try again in a moment.', retry: true }
  }
  if (about === 'tips') {
    return {
      title: "Your score is ready, but the tips didn't load",
      text: 'Nothing is wrong with your essay. Try again in a few minutes.',
      retry: true,
    }
  }
  if (error.code === 'OFFLINE') {
    return {
      title: 'Essay Buddy is offline right now',
      text: 'Your text is still here. Come back a bit later.',
      retry: true,
    }
  }
  return {
    title: "That didn't work",
    text: 'Your text is still here. Please try again.',
    retry: true,
  }
}
