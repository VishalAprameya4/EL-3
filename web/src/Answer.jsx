import { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import gfm from 'remark-gfm';
import math from 'remark-math';
import renderMath from 'rehype-katex';
import 'katex/dist/katex.min.css';

function Code({ children }) {
  const [copied, setCopied] = useState(false);
  const pre = useRef(null);
  const reset = useRef();
  useEffect(() => () => clearTimeout(reset.current), []);
  return (
    <div className="code-panel">
      <pre ref={pre}>{children}</pre>
      <button type="button" onClick={async () => {
        try {
          await navigator.clipboard.writeText(pre.current.textContent);
          setCopied(true);
          clearTimeout(reset.current);
          reset.current = setTimeout(() => setCopied(false), 1300);
        } catch { setCopied(false); }
      }} aria-label="Copy code" aria-live="polite">{copied ? 'Copied' : 'Copy'}</button>
    </div>
  );
}

const components = {
  pre: Code,
  table: ({ children }) => <div className="table-scroll"><table>{children}</table></div>,
  img: ({ alt }) => alt ? <span>{alt}</span> : null,
  a: ({ children }) => <span>{children}</span>,
};
const remark = [gfm, math];
const rehype = [renderMath];

export default function Answer({ text }) {
  return <div className="answer"><ReactMarkdown remarkPlugins={remark} rehypePlugins={rehype} components={components}>{text}</ReactMarkdown></div>;
}
