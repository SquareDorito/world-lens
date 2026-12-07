import { useCallback, useEffect, useRef, useState } from "react";
import { InfoTip } from "./components/InfoTip";
import { DepthCurveChart, LogitLensInteractive } from "./components/LogitLensSection";
import { RegionShiftBox, WeightDiffVisuals } from "./components/NarratorPanel";
import { TransformerXRay } from "./components/TransformerXRay";
import { WorldViewport } from "./components/WorldViewport";
import { BrowserWorldEngine } from "./engine/browserSession";
import { WORLD_SPECS, WorldId } from "./engine/worlds";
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

type EngineKind = "detecting" | "server" | "browser";

function getInitialWorld(): WorldId {
  const w = new URLSearchParams(window.location.search).get("world");
  return w === "kart" ? "kart" : "platformer";
}

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [worldId, setWorldId] = useState<WorldId>(getInitialWorld);
  const [engineKind, setEngineKind] = useState<EngineKind>("detecting");
  const [loadingMsg, setLoadingMsg] = useState<string>("Initializing...");
  const [worldError, setWorldError] = useState<string | null>(null);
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
  const engineCacheRef = useRef<Partial<Record<WorldId, BrowserWorldEngine>>>({});
  const activeBrowserEngineRef = useRef<BrowserWorldEngine | null>(null);
  const queueRef = useRef<Promise<unknown>>(Promise.resolve());
  const alphaTimerRef = useRef<number | null>(null);
  const engineKindRef = useRef<EngineKind>("detecting");
  const worldIdRef = useRef<WorldId>(worldId);

  const worldSpec = WORLD_SPECS[worldId];
  const focusedHead = hoveredHead ?? lockedHead;

  useEffect(() => {
    worldIdRef.current = worldId;
  }, [worldId]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Serialize async ONNX WASM inference calls so sess.run() never overlaps
  const enqueueBrowser = useCallback(<T,>(fn: (eng: BrowserWorldEngine) => Promise<T>) => {
    const next = queueRef.current.then(async () => {
      const eng = activeBrowserEngineRef.current;
      if (!eng) return undefined;
      return fn(eng);
    });
    queueRef.current = next.catch((err) => {
      console.error("[browser-onnx]", err);
    });
    return next;
  }, []);

  const loadServerMetadata = useCallback(async (adapterName?: string) => {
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
      setLockedHead({ layer: dRes.top_heads[0].layer, head: dRes.top_heads[0].head });
    }
  }, []);

  // Boot or switch world engine whenever worldId changes
  useEffect(() => {
    let cancelled = false;
    let ws: WebSocket | null = null;
    let wsTimer: number | null = null;
    const spec = WORLD_SPECS[worldId];

    setWorldError(null);
    setWsConnected(false);
    setHoveredPatch(null);
    setLockedHead(null);

    const boot = async () => {
      const params = new URLSearchParams(window.location.search);
      const forceBrowser = params.get("engine") === "browser";
      const forceServer = params.get("engine") === "server";

      // FastAPI dev server currently hosts the Platformer world; Mario Kart runs directly via Browser ONNX!
      let useServer = false;
      if (worldId === "platformer" && !forceBrowser && (forceServer || !import.meta.env.PROD)) {
        try {
          const r = await fetch("/api/health", { signal: AbortSignal.timeout(1200) });
          const ct = r.headers.get("content-type") || "";
          if (r.ok && ct.includes("application/json")) {
            const j = await r.json();
            if (j?.status === "ok") useServer = true;
          }
        } catch {
          useServer = false;
        }
      }

      if (cancelled) return;

      if (useServer) {
        engineKindRef.current = "server";
        setEngineKind("server");
        activeBrowserEngineRef.current = null;
        await loadServerMetadata();
        if (cancelled) return;

        wsTimer = window.setTimeout(() => {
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
      } else {
        engineKindRef.current = "browser";
        setEngineKind("browser");
        try {
          let eng = engineCacheRef.current[worldId];
          if (!eng) {
            eng = new BrowserWorldEngine(worldId);
            await eng.init((msg) => {
              if (!cancelled) setLoadingMsg(msg);
            });
            if (cancelled) return;
            engineCacheRef.current[worldId] = eng;
          }
          activeBrowserEngineRef.current = eng;
          setHealth(eng.getHealth());
          setAdapters(eng.getAdapters());
          setProbes(eng.probes);
          setWeightDiff(eng.weightDiff);
          if (eng.weightDiff.top_heads?.length) {
            setLockedHead({
              layer: eng.weightDiff.top_heads[0].layer,
              head: eng.weightDiff.top_heads[0].head,
            });
          }
          setLoadingMsg(`Loading ${spec.defaultProbe} probe...`);
          const initial = await eng.loadProbe(spec.defaultProbe);
          if (cancelled) return;
          setStep(initial.step);
          setInspect(initial.inspect);
          setAlpha(initial.step.alpha);
          setWsConnected(true);
          setLoadingMsg("");
        } catch (err) {
          console.error(`Failed to boot ${worldId} ONNX engine:`, err);
          if (!cancelled) {
            setWorldError(
              worldId === "kart"
                ? "Mario Kart (N64 → Switch) ONNX weights are not published yet. Run notebooks/train_kart_colab.ipynb on free Colab T4, unpack world_lens_kart_bundle.zip, and redeploy."
                : `ONNX init error: ${String(err)}`
            );
            setStep(null);
            setInspect(null);
            setWeightDiff(null);
            setProbes([]);
            setLoadingMsg("");
          }
        }
      }
    };

    boot();

    return () => {
      cancelled = true;
      if (wsTimer !== null) window.clearTimeout(wsTimer);
      if (ws) {
        if (ws.readyState === WebSocket.OPEN) {
          ws.close();
        } else if (ws.readyState === WebSocket.CONNECTING) {
          ws.onopen = () => ws?.close();
        }
        if (wsRef.current === ws) wsRef.current = null;
      }
    };
  }, [worldId, loadServerMetadata]);

  const switchWorld = (next: WorldId) => {
    if (next === worldId) return;
    const url = new URL(window.location.href);
    if (next === "platformer") url.searchParams.delete("world");
    else url.searchParams.set("world", next);
    window.history.replaceState({}, "", url.toString());
    setWorldId(next);
  };

  // Unified command dispatcher
  const dispatchCmd = useCallback(
    (msg: Record<string, unknown>) => {
      if (engineKindRef.current === "server") {
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify(msg));
        }
        return;
      }

      if (engineKindRef.current !== "browser") return;
      const type = String(msg.type || "");

      if (type === "step") {
        const action = Number(msg.action ?? 0);
        enqueueBrowser(async (eng) => {
          const res = await eng.step(action);
          setStep(res.step);
          setInspect(res.inspect);
        });
      } else if (type === "set_alpha") {
        const val = Number(msg.alpha ?? 1.0);
        const stepIdx = msg.step_index !== undefined ? Number(msg.step_index) : undefined;
        enqueueBrowser(async (eng) => {
          const res = await eng.setAlpha(val, stepIdx);
          setStep(res.step);
          setInspect(res.inspect);
        });
      } else if (type === "set_mode") {
        const mode = msg.mode === "imagination" ? "imagination" : "anchored";
        enqueueBrowser(async (eng) => {
          const s = eng.setMode(mode);
          if (s) setStep(s);
        });
      } else if (type === "load_probe") {
        const pid = String(msg.probe_id);
        enqueueBrowser(async (eng) => {
          const res = await eng.loadProbe(pid);
          setStep(res.step);
          setInspect(res.inspect);
        });
      } else if (type === "reset") {
        enqueueBrowser(async (eng) => {
          const res = await eng.reset();
          setStep(res.step);
          setInspect(res.inspect);
        });
      } else if (type === "scrub") {
        const idx = Number(msg.step_index ?? 0);
        enqueueBrowser(async (eng) => {
          const res = await eng.scrub(idx);
          if (res) {
            setStep(res.step);
            setInspect(res.inspect);
          }
        });
      } else if (type === "inspect") {
        const idx = msg.step_index !== undefined ? Number(msg.step_index) : undefined;
        const qp = Array.isArray(msg.query_patch)
          ? ([Number(msg.query_patch[0]), Number(msg.query_patch[1])] as [number, number])
          : undefined;
        enqueueBrowser(async (eng) => {
          const res = await eng.inspect(idx, qp);
          setInspect(res);
        });
      }
    },
    [enqueueBrowser]
  );

  // Keyboard play controls (adapts automatically for Platformer vs Mario Kart!)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if (worldIdRef.current === "kart") {
        if (e.code === "ArrowUp" || e.code === "KeyW") {
          e.preventDefault();
          dispatchCmd({ type: "step", action: 0, with_lens: true });
        } else if (e.code === "ArrowLeft" || e.code === "KeyA") {
          e.preventDefault();
          dispatchCmd({ type: "step", action: 1, with_lens: true });
        } else if (e.code === "ArrowRight" || e.code === "KeyD") {
          e.preventDefault();
          dispatchCmd({ type: "step", action: 2, with_lens: true });
        } else if (e.code === "KeyQ" || e.code === "Space") {
          e.preventDefault();
          dispatchCmd({ type: "step", action: 3, with_lens: true });
        } else if (e.code === "KeyE") {
          e.preventDefault();
          dispatchCmd({ type: "step", action: 4, with_lens: true });
        } else if (e.code === "KeyR") {
          e.preventDefault();
          dispatchCmd({ type: "reset" });
        }
        return;
      }

      if (e.code === "ArrowLeft" || e.code === "KeyA") {
        e.preventDefault();
        dispatchCmd({ type: "step", action: 1, with_lens: true });
      } else if (e.code === "ArrowRight" || e.code === "KeyD") {
        e.preventDefault();
        dispatchCmd({ type: "step", action: 2, with_lens: true });
      } else if (e.code === "Space" || e.code === "ArrowUp" || e.code === "KeyW") {
        e.preventDefault();
        dispatchCmd({ type: "step", action: 3, with_lens: true });
      } else if (e.code === "ArrowDown" || e.code === "KeyS" || e.code === "Period") {
        e.preventDefault();
        dispatchCmd({ type: "step", action: 0, with_lens: true });
      } else if (e.code === "KeyR") {
        e.preventDefault();
        dispatchCmd({ type: "reset" });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [dispatchCmd]);

  const handleAlphaChange = (val: number) => {
    setAlpha(val);
    if (alphaTimerRef.current) window.clearTimeout(alphaTimerRef.current);
    alphaTimerRef.current = window.setTimeout(() => {
      dispatchCmd({
        type: "set_alpha",
        alpha: val,
        step_index: step?.step_index,
        with_lens: true,
      });
    }, 35);
  };

  const handleReload = async () => {
    if (engineKind !== "server") return;
    await fetch("/api/reload", { method: "POST" });
    await loadServerMetadata();
    dispatchCmd({ type: "load_probe", probe_id: step?.probe_id || worldSpec.defaultProbe });
  };

  const handleRunArc = () => {
    dispatchCmd({ type: "load_probe", probe_id: worldSpec.defaultProbe });
    let idx = 0;
    const seq = worldSpec.arcActions;
    const id = window.setInterval(() => {
      dispatchCmd({ type: "step", action: seq[idx] ?? 0, with_lens: true });
      idx += 1;
      if (idx >= seq.length) window.clearInterval(id);
    }, 280);
  };

  const jumpToXRayHead = (h: FocusedHead) => {
    setLockedHead(h);
    document.getElementById("sec-xray")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const ready = step?.checkpoints_ready ?? health?.checkpoints_ready ?? false;
  const verdictItems = step?.narration.filter((n) => n.kind === "verdict") ?? [];
  const lensItems = step?.narration.filter((n) => n.kind === "logit_lens") ?? [];
  const attnItems = step?.narration.filter((n) => n.kind === "attention") ?? [];

  const statusText = worldError
    ? "Awaiting Weights"
    : !wsConnected
    ? loadingMsg || "Connecting..."
    : engineKind === "browser"
    ? "Live · ONNX WASM"
    : ready
    ? `Live · ${(health?.device ?? "mps").toUpperCase()}`
    : "Placeholder Weights";

  return (
    <div className="app-shell">
      {/* Top Editorial Masthead */}
      <header className="masthead">
        <div className="masthead-brand">
          <h1 className="serif">world-lens</h1>
          <p className="masthead-sub">
            An Interactive Guide to World-Model Post-Training &amp; Mechanistic Interpretability
          </p>
          <div className="world-tabs" role="tablist" aria-label="Select World Model">
            {(["platformer", "kart"] as WorldId[]).map((wid) => (
              <button
                key={wid}
                role="tab"
                aria-selected={worldId === wid}
                className={`world-tab ${worldId === wid ? "active" : ""}`}
                onClick={() => switchWorld(wid)}
              >
                {WORLD_SPECS[wid].tabLabel}
              </button>
            ))}
          </div>
        </div>

        <div className="masthead-meta">
          <select
            className="select-input"
            value={step?.adapter ?? health?.active_adapter ?? worldSpec.adapterName}
            onChange={(e) => {
              dispatchCmd({ type: "select_adapter", adapter: e.target.value });
              if (engineKind === "server") loadServerMetadata(e.target.value);
            }}
          >
            {adapters.map((a) => (
              <option key={a.name} value={a.name}>
                Adapter: {a.title} (r={a.rank})
              </option>
            ))}
          </select>

          <span className="status-pill mono">
            <span className={`status-dot ${worldError ? "err" : !wsConnected ? "warn" : ready ? "" : "warn"}`} />
            {statusText}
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

      {worldError && (
        <div className="notice-banner">
          <span>
            <strong>{worldSpec.shortTitle}:</strong> {worldError}
          </span>
          <button className="btn" onClick={() => switchWorld("platformer")}>
            Back to Platformer
          </button>
        </div>
      )}

      {engineKind === "server" && !ready && !worldError && (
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
          <div className="chapter-num mono">{worldSpec.chapters.c1Kicker}</div>
          <h2 className="chapter-title serif">{worldSpec.chapters.c1Title}</h2>
          <p className="prose-p">{worldSpec.chapters.c1IntroA}</p>
          <p className="prose-p">{worldSpec.chapters.c1IntroB}</p>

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

          <div className="try-box">
            <div className="try-label mono">Guided Experiments · Click to Run</div>
            <div className="try-actions">
              <button
                className="btn"
                onClick={() => {
                  dispatchCmd({ type: "set_mode", mode: "imagination" });
                  handleAlphaChange(1.0);
                  handleRunArc();
                }}
              >
                {worldSpec.chapters.exp1}
              </button>
              <button
                className="btn"
                onClick={() => {
                  dispatchCmd({ type: "set_mode", mode: "anchored" });
                  dispatchCmd({ type: "load_probe", probe_id: worldSpec.controlProbe });
                }}
              >
                {worldSpec.chapters.exp2}
              </button>
              <button
                className="btn"
                onClick={() => {
                  dispatchCmd({ type: "set_mode", mode: "imagination" });
                  handleAlphaChange(1.5);
                  handleRunArc();
                }}
              >
                {worldSpec.chapters.exp3}
              </button>
            </div>
          </div>
        </aside>

        <div className="chapter-interactive">
          <WorldViewport
            worldSpec={worldSpec}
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
            onModeChange={(m) => dispatchCmd({ type: "set_mode", mode: m })}
            onStepAction={(act) => dispatchCmd({ type: "step", action: act, with_lens: true })}
            onLoadProbe={(id) => dispatchCmd({ type: "load_probe", probe_id: id })}
            onReset={() => dispatchCmd({ type: "reset" })}
            onScrub={(idx) => dispatchCmd({ type: "scrub", step_index: idx })}
            onHoverPatch={setHoveredPatch}
            onClickPatch={(patch) =>
              dispatchCmd({ type: "inspect", step_index: step?.step_index, query_patch: patch })
            }
            onRunJumpArc={handleRunArc}
          />
        </div>
      </section>

      {/* ==================== CHAPTER 02: TRANSFORMER X-RAY ==================== */}
      <section id="sec-xray" className="chapter-grid">
        <aside className="chapter-prose">
          <div className="chapter-num mono">Chapter 02 · Internal Circuits</div>
          <h2 className="chapter-title serif">{worldSpec.chapters.c2Title}</h2>
          <p className="prose-p">{worldSpec.chapters.c2Intro}</p>
          <p className="prose-p">
            Hover any cell in the <strong>6×4 Head Matrix</strong> on the right to see where that
            head shifted its spatial attention (<span className="dir-pos">sage = gained</span>,{" "}
            <span className="dir-neg">crimson = lost</span>) across both{" "}
            <code className="inline-code">t</code> and <code className="inline-code">t−1</code>.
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

          <RegionShiftBox
            step={step}
            focusedHead={focusedHead}
            regionLabels={worldSpec.regionLabels}
          />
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
            onClearPatchLock={() => dispatchCmd({ type: "inspect", step_index: step?.step_index })}
          />
        </div>
      </section>

      {/* ==================== CHAPTER 03: LOGIT LENS ==================== */}
      <section id="sec-lens" className="chapter-grid">
        <aside className="chapter-prose">
          <div className="chapter-num mono">Chapter 03 · Residual Stream Decoding</div>
          <h2 className="chapter-title serif">Where Does the Trajectory Commit?</h2>
          <p className="prose-p">{worldSpec.chapters.c3Intro}</p>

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
            Beyond single-step activations, we inspect the static LoRA weights via exact low-rank
            SVD:{" "}
            <InfoTip
              term="Relative Norm"
              body="‖ΔW‖_F / ‖W₀‖_F shows which layers and projections absorbed the largest change proportional to their base weight scale."
            />
            ,{" "}
            <InfoTip
              term="Effective Rank"
              body="Spectral entropy of ΔW's singular values (1 to r=8). Low effective rank indicates a surgical rank-1 rule edit; higher rank indicates a distributed multi-feature update."
            />
            , and{" "}
            <InfoTip
              term="Subspace Alignment"
              body="Fraction of ΔW's top singular vectors lying inside W₀'s top-16 singular subspace. Low alignment means LoRA wrote new orthogonal ('intruder') directions."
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
