const PATHS = {
  send: 'M12 19V5m-6 6 6-6 6 6',
  expand: 'M14 4h6v6m0-6-7 7M10 20H4v-6m0 6 7-7',
  shrink: 'M20 10h-6V4m0 6 7-7M4 14h6v6m0-6-7 7',
  image: 'M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M15 9h.01',
  close: 'M6 6l12 12M18 6 6 18',
  down: 'M6 10l6 6 6-6',
  copy: 'M9 9h11v11H9zM5 15H4V4h11v1',
  slash: 'M15 5 9 19',
  heart: 'M3 12h4l2-6 4 12 2-6h6',
  clock: 'M12 7v5l3 2M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18',
  play: 'M8 5l11 7-11 7z',
  pause: 'M8 5v14M16 5v14',
  file: 'M6 3h8l4 4v14H6zM14 3v4h4M12 11v6m-3-3 3 3 3-3',
}

export const Icon = ({ name }: { name: keyof typeof PATHS }) => (
  <svg className="icon" viewBox="0 0 24 24" aria-hidden="true"><path d={PATHS[name]} /></svg>
)
