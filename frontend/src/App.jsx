import { useEffect, useState } from 'react'

const API_BASE = import.meta.env.VITE_API_URL || ''

const PRESETS = [
  { role: 'Data Analyst', location: 'Bangalore', currency: 'INR' },
  { role: 'Engineer', location: 'Texas', currency: 'USD' },
  { role: 'Senior React Developer', location: 'London', currency: 'GBP' },
]

const START_STAGES = [
  'Checking request clarity…',
  'Searching live job postings…',
  'Deduplicating & broadening if needed…',
  'Analysing demand, pay & skills…',
  'Drafting your market brief…',
]

const RESUME_STAGES = [
  'Applying your clarification…',
  'Searching live job postings…',
  'Analysing demand, pay & skills…',
  'Drafting your market brief…',
]

function friendlyErrorMessage(status, isResume = false) {
  if (status === 404 && isResume) {
    return 'This session expired or the server restarted. Please start a new search.'
  }
  if (status === 429) {
    return 'Too many requests right now. Please wait a few seconds and try again.'
  }
  if (status === 503) {
    return 'The scouting service is temporarily unavailable. Please try again shortly.'
  }
  if (status >= 500) {
    return isResume
      ? "We couldn't finish building your brief right now. Please try again or start a new search."
      : "Something went wrong while scouting the market. Please try again in a moment."
  }
  return 'Please check your input and try again.'
}

function badgeClass(value) {
  const key = (value || '').toLowerCase().replace(/\s+/g, '-')
  if (key === 'high' || key === 'favourable') return 'badge badge-high'
  if (key === 'medium' || key === 'competitive') return 'badge badge-medium'
  if (key === 'low' || key === 'hard-to-fill') return 'badge badge-low'
  return 'badge badge-dim'
}

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export default function App() {
  const [role, setRole] = useState('')
  const [location, setLocation] = useState('')
  const [seniority, setSeniority] = useState('')
  const [workMode, setWorkMode] = useState('')
  const [currency, setCurrency] = useState('')

  const [loading, setLoading] = useState(false)
  const [stageIndex, setStageIndex] = useState(0)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const [threadId, setThreadId] = useState(null)
  const [pauseData, setPauseData] = useState(null)
  const [answers, setAnswers] = useState('')

  const [brief, setBrief] = useState(null)
  const [markdown, setMarkdown] = useState('')
  const [rawView, setRawView] = useState('none') // 'none' | 'md' | 'json'
  const [copied, setCopied] = useState('')

  useEffect(() => {
    if (!loading) {
      setStageIndex(0)
      return undefined
    }
    const stages = pauseData ? RESUME_STAGES : START_STAGES
    const id = setInterval(() => {
      setStageIndex((prev) => Math.min(prev + 1, stages.length - 1))
    }, 3500)
    return () => clearInterval(id)
  }, [loading, pauseData])

  function applyPreset(preset) {
    setRole(preset.role)
    setLocation(preset.location)
    setCurrency(preset.currency)
    setError('')
  }

  async function handleStart(e) {
    e.preventDefault()
    setError('')
    setNotice('')
    setBrief(null)
    setMarkdown('')
    setPauseData(null)
    setRawView('none')
    setLoading(true)

    try {
      const res = await fetch(`${API_BASE}/api/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ role, location, seniority, work_mode: workMode, currency }),
      })

      let data = null
      try {
        data = await res.json()
      } catch {
        data = null
      }

      if (!res.ok) {
        setError(friendlyErrorMessage(res.status, false))
        return
      }

      setThreadId(data.thread_id)
      if (data.status === 'interrupted') {
        setPauseData({ questions: data.questions || [], reasoning: data.reasoning || '' })
        setAnswers('')
      } else {
        setBrief(data.market_brief)
        setMarkdown(data.brief_markdown || '')
        if (data.partial_data && data.notice) {
          setNotice(data.notice)
        }
      }
    } catch {
      setError('Unable to reach the service right now. Please check your connection and try again.')
    } finally {
      setLoading(false)
    }
  }

  async function handleResume(e) {
    e.preventDefault()
    if (!threadId) return
    setError('')
    setNotice('')
    setLoading(true)

    try {
      const res = await fetch(`${API_BASE}/api/resume`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ thread_id: threadId, answers }),
      })

      let data = null
      try {
        data = await res.json()
      } catch {
        data = null
      }

      if (!res.ok) {
        if (res.status === 404) {
          setPauseData(null)
          setThreadId(null)
        }
        setError(friendlyErrorMessage(res.status, true))
        return
      }

      setPauseData(null)
      setBrief(data.market_brief)
      setMarkdown(data.brief_markdown || '')
      if (data.partial_data && data.notice) {
        setNotice(data.notice)
      }
    } catch {
      setError('Unable to reach the scouting service right now. Please try again in a moment.')
    } finally {
      setLoading(false)
    }
  }

  function handleReset() {
    setThreadId(null)
    setPauseData(null)
    setAnswers('')
    setBrief(null)
    setMarkdown('')
    setError('')
    setNotice('')
    setRawView('none')
  }

  async function copyText(label, text) {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(label)
      setTimeout(() => setCopied(''), 1500)
    } catch {
      setError('Could not copy automatically. Use View Markdown or Download instead.')
    }
  }

  const fileSlug = `${role || 'role'}-${location || 'location'}`
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')

  const activeStage = (pauseData ? RESUME_STAGES : START_STAGES)[stageIndex]

  return (
    <div className="container">
      <header className="hero">
        <h1>Talent Market Scout</h1>
        <p>Turn a hiring request into an evidence-backed talent market brief in seconds.</p>
      </header>

      {error && (
        <div className="feedback-box error-box" role="alert">
          <span className="feedback-dot" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {notice && (
        <div className="feedback-box notice-box" role="status">
          <span className="feedback-dot" aria-hidden="true" />
          <span>{notice}</span>
        </div>
      )}

      <form className="card" onSubmit={handleStart}>
        <div className="grid-2">
          <div>
            <label htmlFor="role">Role *</label>
            <input
              id="role"
              value={role}
              onChange={(e) => setRole(e.target.value)}
              placeholder="e.g. Data Analyst or Engineer"
              required
              disabled={loading || Boolean(pauseData)}
            />
          </div>
          <div>
            <label htmlFor="location">Location *</label>
            <input
              id="location"
              value={location}
              onChange={(e) => setLocation(e.target.value)}
              placeholder="e.g. Bangalore or Texas"
              required
              disabled={loading || Boolean(pauseData)}
            />
          </div>
        </div>

        <div className="grid-3">
          <div>
            <label htmlFor="seniority">Seniority (optional)</label>
            <input
              id="seniority"
              value={seniority}
              onChange={(e) => setSeniority(e.target.value)}
              placeholder="e.g. Senior"
              disabled={loading || Boolean(pauseData)}
            />
          </div>
          <div>
            <label htmlFor="workMode">Work mode (optional)</label>
            <select
              id="workMode"
              value={workMode}
              onChange={(e) => setWorkMode(e.target.value)}
              disabled={loading || Boolean(pauseData)}
            >
              <option value="">Any</option>
              <option value="Remote">Remote</option>
              <option value="Hybrid">Hybrid</option>
              <option value="On-site">On-site</option>
            </select>
          </div>
          <div>
            <label htmlFor="currency">Currency (optional)</label>
            <input
              id="currency"
              value={currency}
              onChange={(e) => setCurrency(e.target.value)}
              placeholder="e.g. USD, INR, GBP"
              maxLength={3}
              disabled={loading || Boolean(pauseData)}
            />
          </div>
        </div>

        {!pauseData && !loading && (
          <div className="preset-row">
            <span className="preset-label">Try:</span>
            {PRESETS.map((p) => (
              <button
                key={`${p.role}-${p.location}`}
                type="button"
                className="preset-chip"
                onClick={() => applyPreset(p)}
              >
                {p.role} · {p.location}
              </button>
            ))}
          </div>
        )}

        <div className="actions">
          <button className="primary" type="submit" disabled={loading || Boolean(pauseData)}>
            {loading && !pauseData ? 'Scouting market…' : 'Generate Brief'}
          </button>
          {(pauseData || brief) && (
            <button className="secondary" type="button" onClick={handleReset} disabled={loading}>
              New Search
            </button>
          )}
          {loading && (
            <span className="status-line">
              <span className="spinner" aria-hidden="true" />
              <span>{activeStage}</span>
            </span>
          )}
        </div>
      </form>

      {pauseData && (
        <form className="card pause-card fade-in" onSubmit={handleResume}>
          <div className="pause-tag">Clarification needed</div>
          <h2>Quick follow-up before searching</h2>
          {pauseData.reasoning && <p className="muted">{pauseData.reasoning}</p>}
          <ol className="question-list">
            {pauseData.questions.map((q, idx) => (
              <li key={idx}>{q}</li>
            ))}
          </ol>
          <label htmlFor="answers">Your answers</label>
          <textarea
            id="answers"
            value={answers}
            onChange={(e) => setAnswers(e.target.value)}
            placeholder="e.g. Software Engineer, Austin, Texas"
            disabled={loading}
          />
          <div className="actions">
            <button className="primary" type="submit" disabled={loading}>
              {loading ? 'Resuming…' : 'Resume & Generate Brief'}
            </button>
          </div>
        </form>
      )}

      {brief && (
        <div className="card brief-card fade-in">
          <div className="brief-header">
            <div>
              <h2>
                {brief.role} — {brief.location}
              </h2>
              <div className="outlook-row">
                <span className={badgeClass(brief.hiring_outlook)}>{brief.hiring_outlook}</span>
                <span className="muted">{brief.outlook_reason}</span>
              </div>
            </div>
            <div className="stat-pill">
              <span className="stat-value">{brief.run_notes?.postings_analysed ?? 0}</span>
              <span className="stat-label">postings</span>
            </div>
          </div>

          <p className="summary-text">{brief.summary}</p>

          <div className="section-title">Key Insights</div>
          <div className="insights-list">
            {(brief.insights || []).map((ins, i) => (
              <div className="insight-item" key={i}>
                <div className="insight-meta">
                  <span className="badge badge-dim">{ins.dimension}</span>
                  <span className={badgeClass(ins.confidence)}>{ins.confidence}</span>
                  <span className="muted">n={ins.posting_count}</span>
                </div>
                <div className="insight-body">{ins.finding}</div>
              </div>
            ))}
          </div>

          <div className="section-title">Recommendations</div>
          <div className="rec-grid">
            <div className="rec-tile">
              <div className="rec-label">Suggested Title</div>
              <div className="rec-value">{brief.recommendations?.suggested_job_title || 'N/A'}</div>
            </div>
            <div className="rec-tile">
              <div className="rec-label">Salary Band</div>
              <div className="rec-value">{brief.recommendations?.salary_band || 'N/A'}</div>
            </div>
          </div>
          <div className="chips">
            {(brief.recommendations?.top_skills_for_jd || []).map((s, i) => (
              <span className="chip" key={i}>{s}</span>
            ))}
          </div>

          <div className="section-title">Run Notes</div>
          <ul className="kv-list muted">
            <li>Postings analysed: {brief.run_notes?.postings_analysed ?? 0}</li>
            <li>Search retries used: {brief.run_notes?.retries_used ?? 0} / 2</li>
            {(brief.run_notes?.questions_asked || []).length > 0 && (
              <li>
                Questions asked: {brief.run_notes.questions_asked.join(' | ')} — Answers:{' '}
                {brief.run_notes.answers_given || '(none)'}
              </li>
            )}
            {(brief.run_notes?.assumptions || []).map((a, i) => (
              <li key={i}>{a}</li>
            ))}
          </ul>

          <div className="actions toolbar">
            <button
              className="secondary"
              type="button"
              onClick={() => setRawView(rawView === 'md' ? 'none' : 'md')}
            >
              {rawView === 'md' ? 'Hide Markdown' : 'View Markdown'}
            </button>
            <button
              className="secondary"
              type="button"
              onClick={() => setRawView(rawView === 'json' ? 'none' : 'json')}
            >
              {rawView === 'json' ? 'Hide JSON' : 'View JSON'}
            </button>
            <button
              className="secondary"
              type="button"
              onClick={() => downloadFile(`${fileSlug}-brief.md`, markdown, 'text/markdown')}
            >
              Download .md
            </button>
            <button
              className="secondary"
              type="button"
              onClick={() =>
                downloadFile(`${fileSlug}-brief.json`, JSON.stringify(brief, null, 2), 'application/json')
              }
            >
              Download .json
            </button>
            <button
              className="secondary"
              type="button"
              onClick={() => copyText('Markdown', markdown)}
            >
              {copied === 'Markdown' ? 'Copied!' : 'Copy .md'}
            </button>
          </div>

          {rawView === 'md' && <pre className="raw-box">{markdown}</pre>}
          {rawView === 'json' && (
            <pre className="raw-box">{JSON.stringify(brief, null, 2)}</pre>
          )}
        </div>
      )}
    </div>
  )
}
