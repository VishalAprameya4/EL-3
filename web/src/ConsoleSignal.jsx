import { useId } from 'react';
import { useReducedMotion } from 'motion/react';

const center = [266, 167];
const trunk = 'M22 167H266';
const upper = 'M266 167H322L376 83H489';
const lower = 'M266 167H322L376 251H489';
const marks = Array.from({ length: 60 }, (_, index) => {
  const angle = index * Math.PI / 30;
  const radius = index % 5 === 0 ? 123 : 129;
  return [
    center[0] + radius * Math.cos(angle), center[1] + radius * Math.sin(angle),
    center[0] + 135 * Math.cos(angle), center[1] + 135 * Math.sin(angle),
  ];
});

export default function ConsoleSignal({ model, phase }) {
  const id = useId();
  const reduced = useReducedMotion();
  const selected = model?.endsWith(':7b') ? 'strong' : model ? 'weak' : '';
  const pulse = selected === 'strong' ? trunk + lower.slice(8) : selected === 'weak' ? trunk + upper.slice(8) : trunk;

  return (
    <svg className="console-signal" viewBox="0 0 510 334" data-route={selected} data-phase={phase ?? 'idle'} aria-hidden="true">
      <defs>
        <radialGradient id={id + '-field'}>
          <stop offset="0" stopColor="#96b63b" stopOpacity=".17" />
          <stop offset="1" stopColor="#91ae36" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={id + '-sweep'} x1="100%" y1="100%" x2="0%" y2="0%">
          <stop offset="0" stopColor="#cdec6b" stopOpacity="0" />
          <stop offset="1" stopColor="#a9da38" stopOpacity=".24" />
        </linearGradient>
      </defs>
      <circle cx="266" cy="167" r="166" fill={'url(#' + id + '-field)'} />
      <path className="scope-guide" d="M266 10V324M10 167H501M114 15h-16v16m336-16h16v16m-336 289h-16v-16m336 16h16v-16" />
      <g className="scope-ticks">
        {marks.map(([x1, y1, x2, y2], index) => <line key={index} x1={x1} x2={x2} y1={y1} y2={y2} />)}
      </g>
      <path className="scope-sweep" d="M266 167V36A131 131 0 0 1 352 68Z" fill={'url(#' + id + '-sweep)'} />
      <circle className="scope-ring" cx="266" cy="167" r="111" />
      <circle className="scope-ring inner" cx="266" cy="167" r="84" />
      <circle className="scope-band" cx="266" cy="167" r="97" pathLength="100" />
      <path className="signal-rail input-rail" d={trunk} />
      <path className="signal-rail weak-rail" d={upper} />
      <path className="signal-rail strong-rail" d={lower} />
      <rect className="signal-node input-rail" x="18" y="163" width="8" height="8" />
      <rect className="signal-node weak-rail" x="485" y="79" width="8" height="8" />
      <rect className="signal-node strong-rail" x="485" y="247" width="8" height="8" />
      <circle className="scope-hub" cx="266" cy="167" r="32" />
      <path className="scope-mark" d="M249 167h11c6 0 8-9 15-9h8m-23 9c6 0 8 9 15 9h8" />
      <text className="signal-text" x="20" y="151">PROMPT</text>
      <text className="signal-text weak-text" x="490" y="65" textAnchor="end">QWEN 1.5B</text>
      <text className="signal-text strong-text" x="490" y="277" textAnchor="end">QWEN 7B</text>
      {phase && !reduced && <circle className="signal-packet" r="4.5" key={selected + phase}>
        <animateMotion path={pulse} dur="1.4s" repeatCount="indefinite" />
      </circle>}
    </svg>
  );
}
