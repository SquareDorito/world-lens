import { useCallback, useEffect, useRef, useState } from "react";
import { InfoTip } from "./components/InfoTip";
import { DepthCurveChart, LogitLensInteractive } from "./components/LogitLensSection";
import { RegionShiftBox, WeightDiffVisuals } from "./components/NarratorPanel";
import { TransformerXRay } from "./components/TransformerXRay";
import { WorldViewport } from "./components/WorldViewport";
import {
  AdapterInfo,
  AttnMode,
  AttnSource,
  FocusedHead,
  HealthResponse,
  InspectPayload,
  ProbeItem,
  StepPayload,
  ViewMode,
  WeightDiffReport,
} from "./types";

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [probes, setProbes] = useState<ProbeItem[]>([]);
  const [weightDiff, setWeightDiff] = useState<WeightDiffReport | null>(null);
  const [wsConnected, setWsConnected] = useState(false);

  const [step, setStep] = useState<StepPayload | null>(null);
  const [inspect, setInspect] = useState<InspectPayload | null>(null);
  const [alpha, setAlpha] = useState(1.0);
  const [viewMode, setViewMode] = useState<ViewMode>("ghost");
  const [attnMode, setAttnMode] = useState<AttnMode>("delta");
  const [attnSource, setAttnSource] = useState<AttnSource>("t");
  const [showAttentionOverlay, setShowAttentionOverlay] = useState(true);

  const [lockedHead, setLockedHead] = useState<FocusedHead | null>(null);
  const [hoveredHead, setHoveredHead] = useState<FocusedHead | null>(null);
  const [hoveredPatch, setHoveredPatch] = useState<[number, number] | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const alphaTimerRef = useRef<number | null>(null);

  const focusedHead = hoveredHead ?? lockedHead;

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const loadMetadata = useCallback(async (adapterName?: string) => {
    try {
      const [hRes, aRes, pRes] = await Promise.all([
        fetch("/api/health").then((r) => r.json()),
        fetch("/api/adapters").then((r) => r.json()),
        fetch("/api/probes").then((r) => r.json()),
      ]);
      setHealth(hRes);
      setAdapters(aRes.adapters ?? []);
      setProbes(pRes.probes ?? []);

      const active = adapterName || hRes.active_adapter || "low_gravity";
      const dRes = await fetch(`/api/model-diff/${active}`).then((r) => r.json());
      setWeightDiff(dRes);

      if (dRes.top_heads?.length) {
        setLockedHead((prev) =>
          prev ?? { layer: dRes.top_heads[0].layer, head: dRes.top_heads[0].head }
        );
      }
    } catch (err) {
      console.error("Failed to fetch metadata:", err);
    }
  }, []);

  useEffect(() => {
    loadMetadata();
  }, [loadMetadata]);

  const sendWs = useCallback((msg: Record<string, unknown>) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(msg));
    }
  }, []);

  // Connect WebSocket (deferred 0ms so React StrictMode's throwaway mount doesn't open/abort a socket)
  useEffect(() => {
    let cancelled = false;
    let ws: WebSocket | null = null;

    const timer = window.setTimeout(() => {
      if (cancelled) return;
      const proto = window.location.protocol === "https:" ? "wss" : "ws";
      const socket = new WebSocket(`${proto}://${window.location.host}/ws/play`);
      ws = socket;
      wsRef.current = socket;

      socket.onopen = () => {
        if (cancelled) {
          socket.close();
          return;
        }
        setWsConnected(true);
      };
      socket.onclose = () => {
        if (!cancelled) setWsConnected(false);
      };
      socket.onmessage = (evt) => {
        if (cancelled) return;
        const data = JSON.parse(evt.data);
        if (data.type === "step") {
          setStep(data as StepPayload);
          setAlpha(data.alpha);
        } else if (data.type === "inspect") {
          setInspect(data as InspectPayload);
        }
      };
    }, 0);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      if (ws) {
        if (ws.readyState === WebSocket.OPEN) {
          ws.close();
        } else if (ws.readyState === WebSocket.CONNECTING) {
          ws.onopen = () => ws?.close();
        }
        if (wsRef.current === ws) wsRef.current = null;
      }
    };
  }, []);

  // Keyboard play controls
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if (e.code === "ArrowLeft" || e.code === "KeyA") {
        e.preventDefault();
        sendWs({ type: "step", action: 1, with_lens: true });
      } else if (e.code === "ArrowRight" || e.code === "KeyD") {
        e.preventDefault();
        sendWs({ type: "step", action: 2, with_lens: true });
      } else if (e.code === "Space" || e.code === "ArrowUp" || e.code === "KeyW") {
        e.preventDefault();
        sendWs({ type: "step", action: 3, with_lens: true });
      } else if (e.code === "ArrowDown" || e.code === "KeyS" || e.code === "Period") {
        e.preventDefault();
        sendWs({ type: "step", action: 0, with_lens: true });
      } else if (e.code === "KeyR") {
        e.preventDefault();
        sendWs({ type: "reset" });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sendWs]);

  const handleAlphaChange = (val: number) => {
    setAlpha(val);
    if (alphaTimerRef.current) window.clearTimeout(alphaTimerRef.current);
    alphaTimerRef.current = window.setTimeout(() => {
      sendWs({
        type: "set_alpha",
        alpha: val,
        step_index: step?.step_index,
        with_lens: true,
      });
    }, 25);
  };

  const handleReload = async () => {
    await fetch("/api/reload", { method: "POST" });
    await loadMetadata();
    sendWs({ type: "load_probe", probe_id: step?.probe_id || "jump_center" });
  };

  const handleRunJumpArc = () => {
    sendWs({ type: "load_probe", probe_id: "jump_center" });
    let count = 0;
    const id = window.setInterval(() => {
      count += 1;
      sendWs({ type: "step", action: 0, with_lens: true });
      if (count >= 5) window.clearInterval(id);
    }, 240);
  };

  const jumpToXRayHead = (h: FocusedHead) => {
    setLockedHead(h);
    document.getElementById("sec-xray")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const ready = step?.checkpoints_ready ?? health?.checkpoints_ready ?? false;
  const verdictItems = step?.narration.filter((n) => n.kind === "verdict") ?? [];
  const lensItems = step?.narration.filter((n) => n.kind === "logit_lens") ?? [];
  const attnItems = step?.narration.filter((n) => n.kind === "attention") ?? [];

  return (
    <div className="app-shell">
      {/* Top Editorial Masthead */}
      <header className="masthead">
        <div className="masthead-brand">
          <h1 className="serif">world-lens</h1>
          <p className="masthead-sub">
            An Interactive Guide to World-Model Post-Training &amp; Mechanistic Interpretability
          </p>
        </div>

        <div className="masthead-meta">
          <select
            className="select-input"
            value={step?.adapter ?? health?.active_adapter ?? "low_gravity"}
            onChange={(e) => {
              sendWs({ type: "select_adapter", adapter: e.target.value });
              loadMetadata(e.target.value);
            }}
          >
            {adapters.map((a) => (
              <option key={a.name} value={a.name}>
                Adapter: {a.title} (r={a.rank})
              </option>
            ))}
          </select>

          <span className="status-pill mono">
            <span className={`status-dot ${!wsConnected ? "err" : ready ? "" : "warn"}`} />
            {!wsConnected
              ? "Disconnected"
              : ready
              ? `Live · ${(health?.device ?? "mps").toUpperCase()}`
              : "Placeholder Weights"}
          </span>

          <span className="status-pill mono">
            {step ? `${step.latency_ms.toFixed(1)} ms` : "-- ms"}
          </span>

          <button
            className="btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? "Dark Slate" : "Light Alabaster"}
          </button>
        </div>
      </header>

      {/* Sticky Editorial Chapter Navigation + Live Alpha Strip */}
      <nav className="chapter-nav">
        <div className="chapter-links mono">
          <a href="#sec-rollout">01 Rollout &amp; α</a>
          <a href="#sec-xray">02 Attention X-Ray</a>
          <a href="#sec-lens">03 Logit Lens</a>
          <a href="#sec-weights">04 Weight Patch Notes</a>
        </div>
        <div className="sticky-alpha mono">
          <span>α = {alpha.toFixed(2)}</span>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={alpha}
            onChange={(e) => handleAlphaChange(parseFloat(e.target.value))}
            className="editorial-range"
            style={{ width: 110, margin: 0 }}
            aria-label="Quick LoRA alpha slider"
          />
        </div>
      </nav>

      {!ready && (
        <div className="notice-banner">
          <span>
            <strong>Awaiting trained checkpoints.</strong> Unpack{" "}
            <code>world_lens_bundle.zip</code> via{" "}
            <code>.venv/bin/python scripts/unpack_colab_bundle.py</code>, then click Reload.
          </span>
          <button className="btn btn-primary" onClick={handleReload}>
            Reload Checkpoints
          </button>
        </div>
      )}

      {/* ==================== CHAPTER 01: ROLLOUT & RULE SHIFT ==================== */}
      <section id="sec-rollout" className="chapter-grid">
        <aside className="chapter-prose">
          <div className="chapter-num mono">Chapter 01 · Dynamics &amp; Post-Training</div>
          <h2 className="chapter-title serif">How a LoRA Adapter Rewrites Gravity</h2>
          <p className="prose-p">
            A discrete world model predicts the next game frame purely from compressed visual
            tokens. Each <code className="inline-code">64×64</code> RGB frame is tiled into an{" "}
            <InfoTip
              term="8×8 VQ-VAE patch grid"
              body="Our strictly-patchwise EMA VQ-VAE maps each non-overlapping 8×8 pixel square to one of 256 codebook IDs, guaranteeing 1:1 alignment between Transformer tokens and screen regions."
            />
            . Given three history frames (<code className="inline-code">t−2, t−1, t</code>) and
            your action, a 6-layer Transformer predicts all 64 next-frame patches in a single pass.
          </p>
          <p className="prose-p">
            We freeze the Base world model trained on <strong>Standard Gravity</strong> (
            <code className="inline-code">g = 2</code>) and attach a rank-8{" "}
            <InfoTip
              term="LoRA adapter"
              body="Low-Rank Adaptation adds a trainable low-rank update ΔW = (s/r)·B·A to Q/K/V/O and MLP layers while freezing 100% of the base weights W₀."
            />{" "}
            trained on <strong>Low Gravity</strong> (<code className="inline-code">g = 1</code>)
            using identical visuals. Drag the <strong>α slider</strong> to interpolate continuously
            between Base (<code className="inline-code">0.0</code>), Low Gravity (
            <code className="inline-code">1.0</code>), and extrapolated ultra-low gravity (
            <code className="inline-code">1.5</code>).
          </p>

          {/* Live Step Behavioral Verdict */}
          {verdictItems.map((item, idx) => (
            <article key={idx} className="narr-card verdict">
              <div className="narr-card-head">
                <span className="narr-card-title">{item.title}</span>
                <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)" }}>
                  Live Verdict
                </span>
              </div>
              <p className="narr-card-text">{item.text}</p>
            </article>
          ))}

          {/* Guided Interactive Experiments */}
          <div className="try-box">
            <div className="try-label mono">Guided Experiments · Click to Run</div>
            <div className="try-actions">
              <button
                className="btn"
                onClick={() => {
                  sendWs({ type: "set_mode", mode: "imagination" });
                  handleAlphaChange(1.0);
                  handleRunJumpArc();
                }}
              >
                1. Play 6-Step Imagination Jump Arc
              </button>
              <button
                className="btn"
                onClick={() => {
                  sendWs({ type: "set_mode", mode: "anchored" });
                  sendWs({ type: "load_probe", probe_id: "floor_walk_right" });
                }}
              >
                2. Test Floor Invariance Control
              </button>
              <button
                className="btn"
                onClick={() => {
                  sendWs({ type: "set_mode", mode: "imagination" });
                  handleAlphaChange(1.5);
                  handleRunJumpArc();
                }}
              >
                3. Extrapolate Beyond Training (α = 1.5)
              </button>
            </div>
          </div>
        </aside>

        <div className="chapter-interactive">
          <WorldViewport
            step={step}
            inspect={inspect}
            probes={probes}
            alpha={alpha}
            viewMode={viewMode}
            attnMode={attnMode}
            attnSource={attnSource}
            showAttentionOverlay={showAttentionOverlay}
            focusedHead={focusedHead}
            hoveredPatch={hoveredPatch}
            onAlphaChange={handleAlphaChange}
            onViewModeChange={setViewMode}
            onModeChange={(m) => sendWs({ type: "set_mode", mode: m })}
            onStepAction={(act) => sendWs({ type: "step", action: act, with_lens: true })}
            onLoadProbe={(id) => sendWs({ type: "load_probe", probe_id: id })}
            onReset={() => sendWs({ type: "reset" })}
            onScrub={(idx) => sendWs({ type: "scrub", step_index: idx })}
            onHoverPatch={setHoveredPatch}
            onClickPatch={(patch) =>
              sendWs({ type: "inspect", step_index: step?.step_index, query_patch: patch })
            }
            onRunJumpArc={handleRunJumpArc}
          />
        </div>
      </section>

      {/* ==================== CHAPTER 02: TRANSFORMER X-RAY ==================== */}
      <section id="sec-xray" className="chapter-grid">
        <aside className="chapter-prose">
          <div className="chapter-num mono">Chapter 02 · Internal Circuits</div>
          <h2 className="chapter-title serif">Tracing Velocity &amp; Attention Heads</h2>
          <p className="prose-p">
            A single frame never reveals whether the player is rising or falling. To simulate
            gravity, attention heads must compare the player&apos;s location in{" "}
            <InfoTip
              term="Frame t and Frame t−1"
              body="Because our platformer uses exact integer pixel physics, the displacement y(t) − y(t−1) exactly encodes vertical velocity v_y with zero hidden state."
            />{" "}
            and route that velocity difference into the next-frame query tokens.
          </p>
          <p className="prose-p">
            Hover any cell in the <strong>6×4 Head Matrix</strong> on the right to see where that
            head shifted its spatial attention (<span className="dir-pos">sage = gained</span>,{" "}
            <span className="dir-neg">crimson = lost</span>) across both <code className="inline-code">t</code>{" "}
            and <code className="inline-code">t−1</code>. Click a citation badge below to lock onto
            the most active heads for the current step:
          </p>

          {attnItems.map((item, idx) => (
            <article key={idx} className="narr-card">
              <div className="narr-card-head">
                <span className="narr-card-title">{item.title}</span>
                {item.citations.length > 0 && (
                  <div className="cite-row">
                    {item.citations.map((c, ci) => (
                      <button
                        key={ci}
                        type="button"
                        className="cite-chip"
                        onClick={() => setLockedHead({ layer: c.layer, head: c.head ?? 0 })}
                      >
                        L{c.layer}
                        {c.head !== undefined ? `·H${c.head}` : ""}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <p className="narr-card-text">{item.text}</p>
            </article>
          ))}

          <RegionShiftBox step={step} focusedHead={focusedHead} />
        </aside>

        <div className="chapter-interactive">
          <TransformerXRay
            step={step}
            inspect={inspect}
            weightDiff={weightDiff}
            focusedHead={focusedHead}
            lockedHead={lockedHead}
            attnMode={attnMode}
            attnSource={attnSource}
            showAttentionOverlay={showAttentionOverlay}
            onHoverHead={setHoveredHead}
            onLockHead={(h) => setLockedHead(h)}
            onAttnModeChange={setAttnMode}
            onAttnSourceChange={setAttnSource}
            onToggleOverlay={() => setShowAttentionOverlay((v) => !v)}
            onClearPatchLock={() => sendWs({ type: "inspect", step_index: step?.step_index })}
          />
        </div>
      </section>

      {/* ==================== CHAPTER 03: LOGIT LENS ==================== */}
      <section id="sec-lens" className="chapter-grid">
        <aside className="chapter-prose">
          <div className="chapter-num mono">Chapter 03 · Residual Stream Decoding</div>
          <h2 className="chapter-title serif">Where Does the Trajectory Commit?</h2>
          <p className="prose-p">
            Because all 64 next-frame patches are predicted in parallel, we can apply the{" "}
            <InfoTip
              term="Logit Lens"
              body="Logit Lens applies the model's final LayerNorm and unembedding matrix early—at every intermediate layer h_l—then decodes the argmax 8×8 tokens through the frozen VQ-VAE into a full 64×64 preview."
            />{" "}
            at every layer simultaneously. Comparing the top row (LoRA) against the bottom row
            (Base) reveals the exact depth where the model stops copying Base physics and commits to
            the higher Low-Gravity arc.
          </p>

          {lensItems.map((item, idx) => (
            <article key={idx} className="narr-card">
              <div className="narr-card-head">
                <span className="narr-card-title">{item.title}</span>
                {item.citations.length > 0 && (
                  <div className="cite-row">
                    {item.citations.map((c, ci) => (
                      <button
                        key={ci}
                        type="button"
                        className="cite-chip"
                        onClick={() => jumpToXRayHead({ layer: c.layer, head: c.head ?? 0 })}
                      >
                        L{c.layer}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <p className="narr-card-text">{item.text}</p>
            </article>
          ))}

          <DepthCurveChart step={step} />
        </aside>

        <div className="chapter-interactive">
          <LogitLensInteractive
            step={step}
            inspect={inspect}
            focusedHead={focusedHead}
            onSelectLayer={(layer) => jumpToXRayHead({ layer, head: focusedHead?.head ?? 0 })}
          />
        </div>
      </section>

      {/* ==================== CHAPTER 04: OFFLINE WEIGHT DIFF ==================== */}
      <section id="sec-weights" className="chapter-grid">
        <aside className="chapter-prose">
          <div className="chapter-num mono">Chapter 04 · Weight-Space Patch Notes</div>
          <h2 className="chapter-title serif">Anatomy of ΔW = (s/r) · B · A</h2>
          <p className="prose-p">
            Beyond single-step activations, we can inspect the static LoRA weights directly via
            exact low-rank SVD. Three measurements tell the full story:{" "}
            <InfoTip
              term="Relative Norm"
              body="‖ΔW‖_F / ‖W₀‖_F shows which layers and projections absorbed the largest change proportional to their base weight scale."
            />
            ,{" "}
            <InfoTip
              term="Effective Rank"
              body="Spectral entropy of ΔW's singular values (between 1 and r=8). Low effective rank indicates a surgical rank-1 rule edit; higher rank indicates a distributed multi-feature update."
            />
            , and{" "}
            <InfoTip
              term="Subspace Alignment"
              body="Fraction of ΔW's top singular vectors lying inside W₀'s top-16 singular subspace. Low alignment means LoRA wrote new orthogonal ('intruder') directions rather than merely rescaling base circuits."
            />
            .
          </p>

          {weightDiff && (
            <>
              <div className="headline-quote serif">{weightDiff.patch_notes.headline}</div>
              {weightDiff.patch_notes.bullets.map((b, i) => (
                <article key={i} className="narr-card">
                  <div className="narr-card-head">
                    <span className="narr-card-title">{b.title}</span>
                    {b.citations.length > 0 && (
                      <div className="cite-row">
                        {b.citations.map((c, ci) => (
                          <button
                            key={ci}
                            type="button"
                            className="cite-chip"
                            onClick={() => jumpToXRayHead({ layer: c.layer, head: c.head ?? 0 })}
                          >
                            L{c.layer}
                            {c.head !== undefined ? `·H${c.head}` : c.module ? `·${c.module}` : ""}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <p className="narr-card-text">{b.text}</p>
                </article>
              ))}
            </>
          )}
        </aside>

        <div className="chapter-interactive">
          <WeightDiffVisuals weightDiff={weightDiff} onFocusHead={jumpToXRayHead} />
        </div>
      </section>
    </div>
  );
}
