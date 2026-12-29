import { useEffect } from 'react'
import Header from './components/Header'
import { usePath } from './hooks/usePath'
import { useScoring } from './hooks/useScoring'
import About from './pages/About'
import Home from './pages/Home'
import Privacy from './pages/Privacy'

const TITLES = { '/about': 'About · Essay Buddy', '/privacy': 'Privacy · Essay Buddy' }

export default function App() {
  const path = usePath()
  // Lives here, not in Home: the essay and the score survive a visit to About.
  const scoring = useScoring()

  useEffect(() => {
    document.title = TITLES[path] ?? 'Essay Buddy: check your IELTS Task 2 essay'
  }, [path])

  return (
    <div className="page">
      <Header path={path} />
      {path === '/about' ? <About /> : path === '/privacy' ? <Privacy /> : <Home s={scoring} />}
      <footer className="wide">We don't save your essay. Essay Buddy is not connected to IELTS.</footer>
    </div>
  )
}
