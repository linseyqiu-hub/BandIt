import { go } from '../hooks/usePath'

// A normal link to one of our own pages. Ctrl+click and "open in new tab"
// still work, because it is a real <a>.
export default function Link({ to, children, ...rest }) {
  function onClick(e) {
    if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    go(to)
  }
  return <a href={to} onClick={onClick} {...rest}>{children}</a>
}
