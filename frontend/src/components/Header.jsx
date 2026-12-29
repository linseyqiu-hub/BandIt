import Buddy from './Buddy'
import Link from './Link'

const PAGES = [['/about', 'About'], ['/privacy', 'Privacy']]

export default function Header({ path }) {
  return (
    <header className="header">
      <div className="wide header-row">
        <Link to="/" className="brand">
          <Buddy size={36} />
          Essay Buddy
        </Link>
        <nav aria-label="Main">
          {PAGES.map(([to, name]) => (
            <Link key={to} to={to} aria-current={path === to ? 'page' : undefined}>{name}</Link>
          ))}
        </nav>
      </div>
    </header>
  )
}
