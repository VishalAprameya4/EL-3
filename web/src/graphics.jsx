import { useId } from 'react';

export function Arrow({ down = false }) {
  return (
    <svg className={down ? 'arrow down' : 'arrow'} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path d="M4.5 12h14.25m-6-6 6 6-6 6" stroke="currentColor" strokeWidth="1.65" strokeLinecap="square" />
    </svg>
  );
}

export function Brand() {
  return (
    <svg viewBox="0 0 36 36" aria-hidden="true" fill="none">
      <path d="M4 18h9c6 0 8-8 14-8h5M13 18c6 0 8 8 14 8h5" stroke="currentColor" strokeWidth="2.7" strokeLinecap="square" />
      <rect x="1" y="15" width="5" height="6" fill="currentColor" />
    </svg>
  );
}

const trunk = 'M42 183H249';
const small = 'M249 183C320 183 333 94 403 94H591';
const large = 'M249 183C320 183 333 268 403 268H591';

export function Diagram({ stage, animate }) {
  const grid = useId();
  const pulse = stage === 2 ? trunk + small.slice(8) : trunk;
  return (
    <svg className="diagram" viewBox="0 0 640 365" role="img"
      aria-label={['A prompt enters the Laya router', 'The router considers two possible routes', 'Illustration of one selected route, through Qwen 1.5B'][stage]} data-stage={stage}>
      <defs>
        <pattern id={grid} width="25" height="25" patternUnits="userSpaceOnUse">
          <path d="M25 0H0V25" fill="none" stroke="#2d3320" strokeWidth="1" />
        </pattern>
      </defs>
      <rect x="0" y="0" width="640" height="365" fill={'url(#' + grid + ')'} />
      <path className="diagram-axis" d="M247 12v337M18 183h605" />
      <circle className="diagram-radar" cx="249" cy="183" r="71" />
      <circle className="diagram-radar" cx="249" cy="183" r="55" />
      <circle className="diagram-ring" cx="249" cy="183" r="37" />
      <path className="trace-line thick" d={trunk} />
      <path className="trace-line small" d={small} />
      <path className="trace-line large" d={large} />
      <path className="trace-dashes" d={trunk + small.slice(8)} />
      <path className="trace-dashes" d={trunk + large.slice(8)} />
      <path className="diagram-node" d="M233 183h11c6 0 9-9 15-9h5m-20 9c6 0 9 9 15 9h5" />
      <rect className="trace-terminal" x="39" y="180" width="6" height="6" />
      <rect className="trace-terminal weak" x="587" y="90" width="8" height="8" />
      <rect className="trace-terminal strong" x="587" y="264" width="8" height="8" />
      <text x="43" y="160">YOUR PROMPT</text><text x="249" y="286" textAnchor="middle">LAYA / ROUTER</text>
      <text x="591" y="76" textAnchor="end">QWEN 1.5B</text>
      <text x="591" y="301" textAnchor="end">QWEN 7B</text>
      {animate && <circle className="trace-pulse" r="4" key={stage}><animateMotion dur="2.25s" repeatCount="indefinite" path={pulse} /></circle>}
    </svg>
  );
}
