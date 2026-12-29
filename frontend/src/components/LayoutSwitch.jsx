const Side = () => (
  <svg width="18" height="16" viewBox="0 0 18 16" fill="none" stroke="currentColor" strokeWidth="1.600" aria-hidden="true">
    <rect x="1" y="1" width="7" height="14" rx="1.500" /><rect x="10.500" y="1" width="6.500" height="14" rx="1.500" />
  </svg>
)
const Stack = () => (
  <svg width="16" height="18" viewBox="0 0 16 18" fill="none" stroke="currentColor" strokeWidth="1.600" aria-hidden="true">
    <rect x="1" y="1" width="14" height="7" rx="1.500" /><rect x="1" y="10.500" width="14" height="6.500" rx="1.500" />
  </svg>
)

// Hidden on phones (index.css): two columns don't fit there.
export default function LayoutSwitch({ layout, setLayout }) {
  return (
    <div className="switch" role="group" aria-label="Page layout">
      <button type="button" aria-pressed={layout === 'side'} onClick={() => setLayout('side')}>
        <Side /> Side by side
      </button>
      <button type="button" aria-pressed={layout === 'stack'} onClick={() => setLayout('stack')}>
        <Stack /> Top to bottom
      </button>
    </div>
  )
}
