import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router-dom'
import { base } from '../lib/api'

type Dashboard = {
  users: number
  attempts: number
  dailyLimit: number
  designs: number
  creators: number
  raters: number
  total: number
  average: number | null
  counts: number[]
  hasMore: boolean
  reviews: { rating: number; feedbackAt: string; feedbackComment: string | null; adapter: string }[]
}

export default function Admin() {
  const [mode, setMode] = useState('live')
  const [days, setDays] = useState('30')
  const [low, setLow] = useState(false)
  const [page, setPage] = useState(1)
  const params = new URLSearchParams({
    mode,
    days,
    low: String(low),
    page: String(page),
  }).toString()
  const q = useQuery({
    queryKey: ['admin', params],
    gcTime: 0,
    refetchOnWindowFocus: true,
    queryFn: async ({ signal }): Promise<Dashboard | null> => {
      const response = await fetch(base + '/api/admin/dashboard?' + params, {
        credentials: 'include',
        signal,
      })
      if (response.status === 403 || response.status === 401) return null
      if (!response.ok) throw Error()
      return response.json()
    },
  })
  const d = q.data
  if (d === null)
    return (
      <section className="wrap blockSpace stack">
        <h2>Admin access required</h2>
        <Link className="textlink" to="/profile">
          Return to profile
        </Link>
      </section>
    )
  return (
    <section className="wrap blockSpace stack admin">
      <div className="label">Administration</div>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h2>Studio overview</h2>
        <button className="textlink" onClick={() => q.refetch()} disabled={q.isFetching}>
          Refresh
        </button>
      </div>
      <div className="flex flex-wrap gap-4">
        <label>
          Design source
          <select
            value={mode}
            onChange={(e) => {
              setMode(e.target.value)
              setPage(1)
            }}
          >
            <option value="live">Live</option>
            <option value="mock">Mock</option>
          </select>
        </label>
        <label>
          Feedback period
          <select
            value={days}
            onChange={(e) => {
              setDays(e.target.value)
              setPage(1)
            }}
          >
            <option value="7">Last 7 days</option>
            <option value="30">Last 30 days</option>
            <option value="all">All time</option>
          </select>
        </label>
      </div>
      {q.isError ? (
        <p role="alert">Couldn’t load analytics. Try refreshing.</p>
      ) : !d ? (
        <p role="status">Loading analytics…</p>
      ) : (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {Object.entries({
              'All accounts': d.users,
              'Live attempts today': d.attempts + ' / ' + d.dailyLimit,
              ['Saved ' + mode + ' designs']: d.designs,
              ['Creators today · ' + mode]: d.creators,
            }).map(([name, value]) => (
              <div className="adminCard" key={name}>
                <p>{name}</p>
                <strong className="text-2xl">{value}</strong>
              </div>
            ))}
          </div>
          <p>Days start at midnight UTC. Creators have at least one design saved from today.</p>
          <div className="grid md:grid-cols-[1fr_2fr] items-start gap-5">
            <div className="adminCard stack">
              <h3>{mode === 'live' ? 'Live' : 'Mock'} ratings</h3>
              <strong className="text-3xl">
                {d.average === null ? 'No ratings' : d.average.toFixed(2) + ' / 5'}
              </strong>
              <p>
                {d.total} ratings from {d.raters} accounts
              </p>
              {[5, 4, 3, 2, 1].map((n) => (
                <div key={n} className="flex gap-3 items-center">
                  {n} ★
                  <progress
                    className="min-w-0 flex-1"
                    max={d.total || 1}
                    value={d.counts[n - 1]}
                    aria-label={n + ' stars'}
                  />
                  {d.counts[n - 1]}
                </div>
              ))}
            </div>
            <div className="adminCard stack min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h3>Recent feedback</h3>
                <button
                  className="textlink"
                  aria-pressed={low}
                  onClick={() => {
                    setLow(!low)
                    setPage(1)
                  }}
                >
                  {low ? 'Show all ratings' : 'Show 1–2 stars only'}
                </button>
              </div>
              {!d.reviews.length && <p>No matching feedback.</p>}
              {d.reviews.map((r, i) => (
                <article key={i} className="border-t border-[var(--line)] pt-4">
                  <div className="flex flex-wrap justify-between gap-2">
                    <strong>{r.rating} / 5 ★</strong>
                    <time dateTime={r.feedbackAt}>
                      {new Date(r.feedbackAt).toLocaleDateString(undefined, { timeZone: 'UTC' })}{' '}
                      UTC
                    </time>
                  </div>
                  <p className="whitespace-pre-wrap my-2">{r.feedbackComment || 'No comment'}</p>
                  <small>Adapter · {r.adapter}</small>
                </article>
              ))}
              {(page > 1 || d.hasMore) && (
                <div className="flex justify-between">
                  <button disabled={page === 1} onClick={() => setPage(page - 1)}>
                    Previous
                  </button>
                  Page {page}
                  <button disabled={!d.hasMore} onClick={() => setPage(page + 1)}>
                    Next
                  </button>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  )
}
