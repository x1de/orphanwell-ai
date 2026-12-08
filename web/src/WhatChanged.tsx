import { useState } from 'react'
import { useLatestRun } from './api/hooks'

/** After a refit, say in plain English what changed and which sites moved most. */
export function WhatChanged({ onSelect }: { onSelect: (id: string) => void }) {
  const { data } = useLatestRun()
  const [hidden, setHidden] = useState<string | null>(null)
  if (!data?.summary || hidden === data.run_id) return null
  return (
    <section className="changed" role="status" aria-label="What changed">
      <header>
        <strong>What changed</strong>
        <button className="close" onClick={() => setHidden(data.run_id)} aria-label="Dismiss">
          ×
        </button>
      </header>
      <p>{data.summary}</p>
      {data.moves.length > 0 && (
        <ul>
          {data.moves.slice(0, 5).map((m) => (
            <li key={m.cand_id}>
              <button className="link" onClick={() => onSelect(m.cand_id)}>
                #{m.old_rank} → #{m.new_rank}
              </button>{' '}
              {m.why}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
