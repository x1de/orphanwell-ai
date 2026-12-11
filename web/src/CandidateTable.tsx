import {
  type ColumnDef,
  createSortedRowModel,
  flexRender,
  rowSortingFeature,
  sortFn_basic,
  tableFeatures,
  useTable,
} from '@tanstack/react-table'
import { useEffect, useRef } from 'react'
import { ACTION_SHORT, type Candidate, fmtM, KINDS } from './kinds'
import { SHAPES } from './shapes'

const features = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns: { basic: sortFn_basic },
})

const columns: ColumnDef<typeof features, Candidate>[] = [
  {
    id: 'rank',
    header: '#',
    accessorFn: (c) => c.properties.rank,
    cell: ({ getValue }) => <span className="rank-num">{getValue() as number}</span>,
  },
  {
    id: 'kind',
    header: 'Kind',
    accessorFn: (c) => c.properties.kind,
    cell: ({ getValue }) => {
      const kind = getValue() as Candidate['properties']['kind']
      return (
        <span className="kind">
          <span className={`shape ${SHAPES[kind]}`} style={{ color: KINDS[kind].color }} />{' '}
          {KINDS[kind].label}
        </span>
      )
    },
  },
  {
    id: 'risk',
    header: 'Risk',
    accessorFn: (c) => c.properties.risk_score,
    cell: ({ getValue }) => (getValue() as number).toFixed(2),
  },
  {
    id: 'prob',
    header: 'P(well)',
    accessorFn: (c) => c.properties.probability,
    cell: ({ getValue }) => `${Math.round((getValue() as number) * 100)}%`,
  },
  {
    id: 'action',
    header: 'Next step',
    accessorFn: (c) => c.properties.action ?? '',
    cell: ({ getValue }) => {
      const a = getValue() as string
      return <span className={`action ${a}`}>{ACTION_SHORT[a] ?? '–'}</span>
    },
  },
  {
    id: 'water',
    header: 'Water well',
    accessorFn: (c) => c.properties.dist_water_well_m ?? Infinity,
    cell: ({ row }) => fmtM(row.original.properties.dist_water_well_m),
  },
]

type Props = {
  rows: Candidate[]
  selectedId: string | null
  onSelect: (id: string) => void
}

export function CandidateTable({ rows, selectedId, onSelect }: Props) {
  const table = useTable({
    features,
    columns,
    data: rows,
    getRowId: (c) => c.id,
  })
  const body = useRef<HTMLTableSectionElement>(null)

  // A pick on the map scrolls its row into view.
  useEffect(() => {
    body.current
      ?.querySelector(`[data-id="${selectedId}"]`)
      ?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [selectedId])

  return (
    <table className="ranked" aria-label="Ranked candidates">
      <thead>
        {table.getHeaderGroups().map((g) => (
          <tr key={g.id}>
            {g.headers.map((h) => {
              const sorted = h.column.getIsSorted()
              return (
                <th
                  key={h.id}
                  aria-sort={sorted ? (sorted === 'asc' ? 'ascending' : 'descending') : 'none'}
                >
                  <button onClick={h.column.getToggleSortingHandler()}>
                    {flexRender(h.column.columnDef.header, h.getContext())}
                    {sorted === 'asc' ? ' ▲' : sorted === 'desc' ? ' ▼' : ''}
                  </button>
                </th>
              )
            })}
          </tr>
        ))}
      </thead>
      <tbody ref={body}>
        {table.getRowModel().rows.map((row) => (
          <tr
            key={row.id}
            data-id={row.id}
            tabIndex={0}
            aria-selected={row.id === selectedId}
            onClick={() => onSelect(row.id)}
            onKeyDown={(e) => {
              const go = (el: Element | null | undefined) => {
                if (!(el instanceof HTMLElement)) return
                e.preventDefault()
                el.focus()
                onSelect(el.dataset.id!)
              }
              if (e.key === 'Enter' || e.key === ' ') go(e.currentTarget)
              if (e.key === 'ArrowDown') go(e.currentTarget.nextElementSibling)
              if (e.key === 'ArrowUp') go(e.currentTarget.previousElementSibling)
            }}
          >
            {row.getAllCells().map((cell) => (
              <td key={cell.id}>{flexRender(cell.column.columnDef.cell, cell.getContext())}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
