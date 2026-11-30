import { memo, lazy, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Arrow, Brand } from './graphics.jsx';
import ConsoleSignal from './ConsoleSignal.jsx';
import './console.css';

const Answer = lazy(() => import('./Answer.jsx'));
const WEAK = 'qwen2.5:1.5b';
const STRONG = 'qwen2.5:7b';
const TARGETS = [[10, 'Cheapest'], [25, 'Efficient'], [50, 'Balanced'], [75, 'Advanced'], [90, 'Best']];
const EXAMPLES = [
  ['Math', 'Work out the odds', 'Two fair dice are rolled. What is the probability that their sum is 9? Show the reasoning.'],
  ['Finance', 'Trace the cash flow', 'How can a profitable business still run out of cash? Give a simple numerical example.'],
  ['Logic', 'Find the right order', 'Four tasks, A, B, C, and D, must run in order. A is before C, D is before B, B is before C, and A is after B. What is the only valid order?'],
  ['Code', 'Deduplicate a list', 'Write a short Python function that removes duplicates, preserving order. Explain its time complexity.'],
];
const PHASE = { routing: 'Evaluating prompt', retry: 'Direct 7B retry', waiting: 'Waiting for Ollama', generating: 'Receiving response' };
let nextId = 0;

async function readEvents(response, onEvent) {
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(result.message || 'The local runtime could not start the request.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffered = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffered += decoder.decode(value, { stream: true });
      const lines = buffered.split('\n');
      buffered = lines.pop();
      for (const line of lines) if (line.trim()) onEvent(JSON.parse(line));
    }
    buffered += decoder.decode();
    if (buffered.trim()) onEvent(JSON.parse(buffered));
  } finally {
    reader.releaseLock();
  }
}

function RouteStamp({ reply }) {
  const { model, reason, score, latency, answer_seconds: seconds, done_reason: stop } = reply;
  if (!model) return null;
  const note = { too_long: 'Shortened router input', fallback: 'Fallback', retry: 'Direct retry' }[reason];
  const metrics = [
    typeof score === 'number' && 'Score ' + score.toFixed(2),
    typeof latency === 'number' && Math.round(latency) + ' ms routing',
    typeof seconds === 'number' && seconds.toFixed(1) + ' s generation',
    note,
    stop === 'length' && ('Output limit' + (reply.max_output_tokens ? ' · ' + reply.max_output_tokens + ' tokens' : ' reached')),
  ].filter(Boolean);
  return (
    <div className="route-stamp mono" data-model={model === STRONG ? 'strong' : 'weak'}>
      <b>{model}</b>{metrics.map(metric => <span key={metric}>{metric}</span>)}
    </div>
  );
}

const Turn = memo(function Turn({ turn, onRetry, busy }) {
  const retryable = turn.replies.some(reply => reply.model === WEAK && reply.content && !reply.phase)
    && !turn.replies.some(reply => reply.reason === 'retry' && !reply.error);
  return (
    <article className="turn">
      <div className="turn-label mono"><i /> INPUT</div>
      <p className="user-prompt">{turn.message}</p>
      {turn.replies.map(reply => (
        <div className="reply" key={reply.id}>
          {reply.phase && <div className="reply-phase mono" role="status"><i />{PHASE[reply.phase]}</div>}
          {reply.reason === 'retry' && !reply.phase && <div className="reply-phase mono">7B RETRY</div>}
          {reply.content && <Suspense fallback={<p>{reply.content}</p>}><Answer text={reply.content} /></Suspense>}
          {reply.error && <p className="reply-error" role="alert">{reply.error}</p>}
          <RouteStamp reply={reply} />
        </div>
      ))}
      {retryable && <button type="button" className="retry-button mono" disabled={busy} onClick={() => onRetry(turn)}>
        Retry with 7B <Arrow />
      </button>}
    </article>
  );
});

function Runtime({ status, refresh }) {
  const models = status?.models ?? [];
  return (
    <div className="runtime-panel">
      <div className="runtime-heading mono">LOCAL RUNTIME
        <button className="refresh" onClick={refresh} type="button" aria-label="Refresh local runtime" title="Refresh local runtime">
          <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M20 11a8 8 0 1 0-1.8 6M20 5v6h-6" stroke="currentColor" strokeWidth="1.6" /></svg>
        </button>
      </div>
      <div className="status-row"><i data-online={!!status && !status.serviceIssue} />
        {status ? status.serviceIssue ? 'Ollama unavailable' : 'Ollama connected' : 'Checking Ollama'}
      </div>
      {[WEAK, STRONG].map(model => <div className="model-row" key={model}>
        <span>{model}</span><span data-installed={models.includes(model)}>{models.includes(model) ? 'Ready' : status && !status.serviceIssue ? 'Missing' : '—'}</span>
      </div>)}
      {status?.serviceIssue && <p className="runtime-note">{status.serviceIssue}</p>}
      {status && !status.serviceIssue && [WEAK, STRONG].filter(model => !models.includes(model)).map(model => (
        <p className="runtime-note" key={model}><code>{'ollama pull ' + model}</code></p>
      ))}
    </div>
  );
}

export default function Console() {
  const [status, setStatus] = useState(null);
  const [target, setTarget] = useState(50);
  const [turns, setTurns] = useState([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const inputNode = useRef(null);
  const scroll = useRef(null);
  const follow = useRef(true);
  const active = useRef(false);
  const statusJob = useRef(false);

  const refresh = useCallback(async () => {
    if (statusJob.current) return;
    statusJob.current = true;
    try {
      const response = await fetch('/api/status');
      if (!response.ok) throw new Error('Runtime unavailable');
      setStatus(await response.json());
    } catch {
      setStatus({ models: [], serviceIssue: 'The local runtime did not respond. Refresh to try again.' });
    } finally {
      statusJob.current = false;
    }
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(() => { if (!document.hidden) refresh(); }, 15_000);
    return () => clearInterval(timer);
  }, [refresh]);

  useLayoutEffect(() => {
    const screen = scroll.current;
    if (screen && follow.current) screen.scrollTop = screen.scrollHeight;
  }, [turns]);

  const submit = useCallback(async (message, previousTurn) => {
    if (!status || status.routerIssue || status.serviceIssue || !message.trim() || active.current) return;
    active.current = true;
    setBusy(true);
    const retry = Boolean(previousTurn);
    const turnId = previousTurn?.id ?? ++nextId;
    const reply = { id: ++nextId, content: '', phase: retry ? 'retry' : 'routing' };
    setTurns(current => retry
      ? current.map(item => item.id === turnId ? { ...item, replies: [...item.replies, { ...reply }] } : item)
      : [...current, { id: turnId, message, replies: [{ ...reply }] }]
    );
    if (!retry) setInput('');

    let updateTimer = null;
    function publish() {
      const snapshot = { ...reply };
      setTurns(current => current.map(item => item.id === turnId ? {
        ...item, replies: item.replies.map(answer => answer.id === reply.id ? snapshot : answer),
      } : item));
    }
    try {
      const response = await fetch('/api/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, targetShare: target / 100, retry }),
      });
      let completed = false;
      await readEvents(response, event => {
        if (event.type === 'phase') reply.phase = event.phase;
        if (event.type === 'route') Object.assign(reply, {
          model: event.model, reason: event.reason, score: event.score, latency: event.latency,
        });
        if (event.type === 'delta') reply.content += event.text;
        if (event.type === 'done') {
          completed = true;
          Object.assign(reply, {
            answer_seconds: event.answer_seconds, done_reason: event.done_reason, max_output_tokens: event.max_output_tokens,
          });
        }
        if (event.type === 'error') { completed = true; reply.error = event.message; }
        if (updateTimer === null) updateTimer = setTimeout(() => { updateTimer = null; publish(); }, 45);
      });
      if (!completed) reply.error = 'The stream ended before the reply finished. Try again.';
    } catch (error) {
      if (error instanceof SyntaxError) reply.error = 'The local server sent an interrupted reply. Try again.';
      else if (error instanceof TypeError) reply.error = 'The local server did not respond. Try again.';
      else reply.error = error.message;
    } finally {
      clearTimeout(updateTimer);
      reply.phase = null;
      if (reply.reason === 'empty') setTurns(current => current.filter(item => item.id !== turnId));
      else publish();
      active.current = false;
      setBusy(false);
    }
  }, [status, target]);

  const onRetry = useCallback(turn => submit(turn.message, turn), [submit]);
  const ready = !!status && !status.serviceIssue && !status.routerIssue;
  const allReplies = turns.flatMap(turn => turn.replies);
  const replies = allReplies.filter(reply => reply.content && reply.model && !reply.phase);
  const strong = replies.filter(reply => reply.model === STRONG).length;
  const retries = allReplies.filter(reply => reply.reason === 'retry').length;
  const actual = replies.length ? Math.round(strong / replies.length * 100) + '%' : '—';

  function send(event) {
    event.preventDefault();
    submit(input);
  }

  const lastReply = allReplies.reduce((latest, reply) => !latest || reply.id > latest.id ? reply : latest, null);
  const liveReply = allReplies.find(reply => reply.phase) ?? lastReply;
  const routeText = liveReply?.phase ? PHASE[liveReply.phase]
    : liveReply?.error ? 'Reply interrupted'
    : liveReply?.model ? 'Response delivered'
    : liveReply ? 'No model needed' : 'Awaiting prompt';

  function clearChat() {
    setTurns([]);
    setInput('');
    follow.current = true;
    inputNode.current?.focus();
  }

  return (
    <div className="console-page">
      <a href="#workspace" className="skip">Skip to console</a>
      <header className="console-top">
        <div className="console-top-inner">
          <a className="wordmark" href="/" aria-label="Laya home"><Brand />laya<span>.</span></a>
          <span className="console-brand mono">Console</span>
          <a href="/" className="console-home"><Arrow /> Back to Laya</a>
        </div>
      </header>

      <main className="console-layout">
        <aside className="station-controls" id="routing-controls" aria-label="Routing controls">
          <div className="control-heading"><h2>Routing controls</h2><a href="#workspace">Back to console</a></div>
          <Runtime status={status} refresh={refresh} />
          <fieldset className="target">
            <legend className="mono">7B target share</legend>
            <div className="target-options">
              {TARGETS.map(([share, name]) => <label key={share} title={name}>
                <input type="radio" name="target" value={share} checked={target === share} disabled={busy}
                  onChange={() => setTarget(share)} /><span>{share}%<span className="sr-only"> {name}</span></span>
              </label>)}
            </div>
            <p>{TARGETS.find(([share]) => share === target)[1]} · {target}% target</p>
          </fieldset>

          <div className="session-panel">
            <h3 className="mono">This session</h3>
            <div className="session-total"><strong>{actual}</strong><span>Actual 7B share</span></div>
            <div className="session-distribution" aria-hidden="true" data-empty={!replies.length}>
              <i style={{ width: replies.length ? ((replies.length - strong) / replies.length * 100) + '%' : 0 }} />
            </div>
            <div className="session-counts mono"><span>1.5B <b>{replies.length - strong}</b></span>
              <span>7B <b>{strong}</b></span><span>Retries <b>{retries}</b></span></div>
          </div>
          <p className="console-privacy"><i /> Chat stays in this tab.</p>
        </aside>

        <section id="workspace" className="console-deck" aria-label="Laya workspace" tabIndex="-1">
          <h1 className="sr-only">Laya Console</h1>
          <header className="deck-bar">
            <div className="deck-state mono" role="status"><i data-active={busy} />{routeText}</div>
            <div className="deck-actions">
              <a className="controls-link" href="#routing-controls">Settings</a>
              <button type="button" className="clear-chat" onClick={clearChat} disabled={!turns.length || busy}>Clear chat</button>
            </div>
          </header>

          {turns.length ? (
            <div className="conversation-layout">
              <div className="terminal-scroll" role="region" aria-label="Chat transcript" tabIndex="0" ref={scroll}
                onScroll={event => {
                  const node = event.currentTarget;
                  follow.current = node.scrollHeight - node.scrollTop - node.clientHeight < 100;
                }}>
                {turns.map(turn => <Turn key={turn.id} turn={turn} onRetry={onRetry} busy={busy} />)}
              </div>
              <div className="route-monitor">
                <div className="monitor-label mono">Signal path</div>
                <ConsoleSignal model={liveReply?.model} phase={liveReply?.phase} />
                <div className="monitor-caption mono">{liveReply?.model ?? routeText}</div>
              </div>
            </div>
          ) : (
            <div className="prompt-rack">
              <div className="prompt-rack-label mono">Try a prompt</div>
              <div className="prompt-options" aria-label="Example prompts">
                {EXAMPLES.map(([label, title, prompt]) => (
                  <button type="button" key={label} title={prompt}
                    onClick={() => { setInput(prompt); inputNode.current?.focus(); }}>
                    <span className="mono">{label}</span><strong>{title}</strong><Arrow />
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="console-input-area">
            {status?.routerIssue && <p className="setup-message" role="status"><strong>Router setup needed.</strong> {status.routerIssue}</p>}
            <form className="composer" onSubmit={send}>
              <label className="sr-only" htmlFor="prompt">Your prompt</label>
              <span className="composer-lead" aria-hidden="true">›_</span>
              <textarea id="prompt" ref={inputNode} rows="2" maxLength={12_000}
                value={input} onChange={event => setInput(event.target.value)} disabled={busy} placeholder="Type a prompt…"
                onKeyDown={event => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    if (ready) send(event);
                  }
                }} />
              <button type="submit" className="send" disabled={!ready || !input.trim() || busy}
                aria-label={busy ? 'Processing prompt' : 'Send prompt'} title="Send prompt"><span>Send</span><Arrow /></button>
            </form>
            <div className="composer-foot mono"><span>English prompts</span><span><kbd>Enter</kbd> to send</span></div>
          </div>
        </section>
      </main>
    </div>
  );
}
