import { useCallback, useEffect, useRef, useState } from "react";
import { NarratorPanel } from "./components/NarratorPanel";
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

  // Connect WebSocket (deferred by 0ms so React StrictMode's throwaway mount doesn't open/abort a dead socket)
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

  // Keyboard play controls (Arrow/WASD + Space + R)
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

  const ready = step?.checkpoints_ready ?? health?.checkpoints_ready ?? false;

  return (
    <div className="app-shell">
      <header className="masthead">
        <div className="masthead-brand">
          <h1 className="serif">world-lens</h1>
          <p className="masthead-sub">
            Interactive Post-Training &amp; Mechanistic Interpretability Workbench for Discrete World Models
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

      {!ready && (
        <div className="notice-banner">
          <span>
            <strong>Awaiting trained checkpoints.</strong> Run the free Colab T4 notebook, unpack{" "}
            <code>world_lens_bundle.zip</code> via{" "}
            <code>.venv/bin/python scripts/unpack_colab_bundle.py</code>, then click Reload.
          </span>
          <button className="btn btn-primary" onClick={handleReload}>
            Reload Checkpoints
          </button>
        </div>
      )}

      <main className="workbench-grid">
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

        <NarratorPanel
          step={step}
          weightDiff={weightDiff}
          focusedHead={focusedHead}
          onFocusHead={(h) => setLockedHead(h)}
        />
      </main>
    </div>
  );
}
