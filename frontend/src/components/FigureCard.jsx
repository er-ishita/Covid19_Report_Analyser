import { FIGURE_PATH } from '../data/reportData.js'

export default function FigureCard({ figure, span2 = false }) {
  return (
    <figure className={`figure${span2 ? ' span-2' : ''}`}>
      <figcaption className="fig-title">{figure.title}</figcaption>
      <div className="fig-caption">{figure.caption}</div>
      <img
        src={FIGURE_PATH(figure.id)}
        alt={figure.title}
        loading="lazy"
      />
    </figure>
  )
}
