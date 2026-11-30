import { lazy, Suspense, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  MotionConfig, motion, useInView, useMotionValue, useMotionValueEvent, useReducedMotion,
  useScroll, useSpring, useTransform,
} from 'motion/react';

import DecryptedText from './react-bits/DecryptedText.jsx';
import { Arrow, Brand, Diagram } from './graphics.jsx';
import './style.css';

const Console = lazy(() => import('./Console.jsx'));

const steps = [
  { label: 'Input', heading: 'Start with a thought.', text: 'An equation, a code question, a half-formed idea. NexusRoute looks at the message you just sent.' },
  { label: 'Decision', heading: 'Find the right engine.', text: 'The router estimates whether the prompt needs more capacity. Your target share controls how often NexusRoute aims to send work to 7B.' },
  { label: 'Output', heading: 'Follow the answer.', text: 'Only the chosen Qwen model runs. Its answer streams back with the route, the score, and the time it took.' },
];

function Header() {
  return (
    <header className="bar">
      <div className="shell bar-inner">
        <a className="wordmark" href="#top" aria-label="NexusRoute home"><Brand />NexusRoute<span>.</span></a>
        <nav aria-label="Main">
          <a href="#signal">Signal path</a>
          <a href="#engines">Engines</a>
        </nav>
        <a href="/console" className="nav-cta">Open console <Arrow /></a>
      </div>
    </header>
  );
}

function Hero() {
  const area = useRef(null);
  const reduced = useReducedMotion();
  const { scrollYProgress } = useScroll({ target: area, offset: ['start start', 'end start'] });
  const y = useTransform(scrollYProgress, [0, 1], [0, 135]);
  const scale = useTransform(scrollYProgress, [0, 1], [1, 1.18]);
  const rawTiltX = useMotionValue(0);
  const rawTiltY = useMotionValue(0);
  const tiltX = useSpring(rawTiltX, { stiffness: 115, damping: 25 });
  const tiltY = useSpring(rawTiltY, { stiffness: 115, damping: 25 });

  function aim(event) {
    if (reduced || event.pointerType !== 'mouse') return;
    const box = event.currentTarget.getBoundingClientRect();
    rawTiltX.set((event.clientX - box.left - box.width / 2) * 0.075);
    rawTiltY.set((event.clientY - box.top - box.height / 2) * 0.075);
  }

  return (
    <section
      className="hero" ref={area} onPointerMove={aim}
      onPointerLeave={() => { rawTiltX.set(0); rawTiltY.set(0); }}
    >
      <div className="hero-grid" aria-hidden="true" />
      <div className="art-window" aria-hidden="true">
        <motion.div className="art-scroll" style={reduced ? undefined : { y, scale }}>
          <motion.img
            className="hero-art" src="/routing-knot.webp" alt="" width="1100" height="1100"
            fetchPriority="high" style={reduced ? undefined : { x: tiltX, y: tiltY }}
          />
        </motion.div>
        <div className="art-vignette" />
      </div>
      <div className="shell hero-inner">
        <div className="hero-content">
          <div className="hero-tag mono entrance"><i />
            <DecryptedText text="ON-DEVICE AI ROUTING" speed={24} sequential animateOn="view" encryptedClassName="cipher" />
          </div>
          <h1><span className="reveal-line"><span>One prompt.</span></span>
            <span className="reveal-line bright"><span>Two paths.</span></span></h1>
          <p className="entrance">Meet NexusRoute. A local assistant that picks which Qwen model answers each question.</p>
          <div className="hero-actions entrance">
            <a href="/console" className="cta cta-lime">Enter the console <Arrow /></a>
            <a href="#signal" className="text-action">Follow the signal</a>
          </div>
        </div>
        <div className="art-annotation mono" aria-hidden="true">
          <span className="annotation-line" /><span>1 INPUT<span>2 POSSIBLE ROUTES</span></span>
        </div>
        <a className="hero-scroll mono" href="#signal"><span className="scroll-glyph"><Arrow down /></span>SCROLL TO TRACE A PROMPT</a>
        <span className="hero-local mono"><span className="tiny-dot" /> LOCAL BY DESIGN</span>
      </div>
    </section>
  );
}

function Trace() {
  const track = useRef(null);
  const [stage, setStage] = useState(0);
  const reduced = useReducedMotion();
  const diagram = useRef(null);
  const visible = useInView(diagram, { margin: '0px 0px 100px 0px' });
  const { scrollYProgress } = useScroll({ target: track, offset: ['start 72%', 'end 67%'] });
  useMotionValueEvent(scrollYProgress, 'change', value => setStage(Math.min(steps.length - 1, Math.floor(value * steps.length))));
  const current = steps[stage];

  return (
    <section id="signal" className="paper story">
      <div className="shell">
        <div className="section-kicker mono"><span /> THE SIGNAL PATH</div>
        <motion.h2
          initial={reduced ? false : { opacity: 0, y: 36 }}
          whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: .35 }}
          transition={{ duration: .6, ease: [0.22, 1, 0.36, 1] }}
        >From thought<br />to <em>signal.</em></motion.h2>

        <div className="trace-layout" ref={track}>
          <div className="trace-figure" ref={diagram}>
            <div className="trace-panel">
              <div className="trace-header mono"><span><i /> SIGNAL MAP</span><span>ILLUSTRATION</span></div>
              <Diagram stage={stage} animate={visible && !reduced} />
              <div className="trace-footer mono">
                <span><b>{'0' + (stage + 1)}</b> / 03 <b className="trace-active">{current.label}</b></span>
                <div className="trace-progress" aria-hidden="true">
                  {steps.map((step, index) => <i key={step.label} data-active={index <= stage} />)}
                </div>
              </div>
            </div>
          </div>
          <div className="trace-steps">
            {steps.map((step, index) => (
              <article className="trace-step" data-active={index === stage} key={step.label}>
                <span className="mono step-id"><b>{'0' + (index + 1)}</b> {step.label}</span>
                <h3>{step.heading}</h3>
                <p>{step.text}</p>
              </article>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

function Engines() {
  const [hovered, setHovered] = useState(null);
  return (
    <section id="engines" className="engines">
      <div className="shell">
        <div className="section-kicker mono"><span /> THE MODEL PAIR</div>
        <h2>Two engines.<br /><em>One decision.</em></h2>
        <div className="engine-pair" data-hovered={hovered}>
          <article className="engine engine-small" onPointerEnter={() => setHovered('small')} onPointerLeave={() => setHovered(null)}>
            <div className="engine-top mono"><i /> QWEN 2.5</div><strong>1.5<span>B</span></strong>
            <div className="engine-copy"><h3>Everyday work.</h3><p>The smaller model handles straightforward questions and quick tasks.</p></div>
          </article>
          <article className="engine engine-large" onPointerEnter={() => setHovered('large')} onPointerLeave={() => setHovered(null)}>
            <div className="engine-top mono"><i /> QWEN 2.5</div><strong>7<span>B</span></strong>
            <div className="engine-copy"><h3>Room to reason.</h3><p>The larger model takes prompts that the router flags as more demanding.</p></div>
          </article>
        </div>
      </div>
    </section>
  );
}

function App() {
  return (
    <MotionConfig reducedMotion="user">
      <div id="top" />
      <a href="#main" className="skip">Skip to content</a>
      <Header />
      <main id="main">
        <Hero />
        <Trace />
        <Engines />
      </main>
      <footer className="foot">
        <div className="shell"><a className="wordmark" href="#top" aria-label="NexusRoute home"><Brand />NexusRoute<span>.</span></a><p>Runs locally. Chats live in this tab.</p><a href="/console">Open console</a></div>
      </footer>
    </MotionConfig>
  );
}

const onConsole = window.location.pathname.replace(/\/$/, '') === '/console';
if (onConsole) document.title = 'NexusRoute Console';

createRoot(document.getElementById('root')).render(
  onConsole ? <Suspense fallback={<p className="console-loading" role="status">Opening console…</p>}><Console /></Suspense> : <App />,
);
