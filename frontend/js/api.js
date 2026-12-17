// Backend client: resolves URLs, reads /health, and wraps the /ws/infer WebSocket protocol.

import { CONFIG } from "./config.js";

/** WebSocket URL from config, or same-origin when config leaves it empty. */
export function defaultWsUrl() {
  if (CONFIG.BACKEND_WS_URL) return CONFIG.BACKEND_WS_URL;
  const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${wsProtocol}//${window.location.host}/ws/infer`;
}

/** ws://host:port/ws/infer -> http://host:port (base URL for the REST endpoints). */
export function httpBaseFromWsUrl(wsUrl) {
  const url = new URL(wsUrl);
  url.protocol = url.protocol === "wss:" ? "https:" : "http:";
  return url.origin;
}

/** Confidence threshold from GET /health, or the config fallback if the backend doesn't answer in time. */
export async function fetchConfidenceThreshold(wsUrl) {
  try {
    const res = await fetch(`${httpBaseFromWsUrl(wsUrl)}/health`, {
      signal: AbortSignal.timeout(CONFIG.HEALTH_TIMEOUT_MS),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const body = await res.json();
    if (typeof body.confidence_threshold === "number") return body.confidence_threshold;
  } catch (err) {
    console.warn("could not read /health, using default threshold:", err);
  }
  return CONFIG.DEFAULT_CONFIDENCE_THRESHOLD;
}

/**
 * Open /ws/infer. Throws if the URL is invalid. Server messages are JSON:
 *   {type: "prediction", class_name, confidence, is_confident}   when a sign ends
 *   {type: "status", state: "idle" | "recording", landmarks}     once per processed frame
 *   {type: "error", message}                                      a frame could not be used
 * onClose receives the CloseEvent (code 1013 = server busy, 1011 = server error, 1006 = no connection).
 */
export function connectInference(url, { onOpen, onClose, onStatus, onPrediction, onServerError }) {
  const ws = new WebSocket(url);
  ws.onopen = () => onOpen?.();
  ws.onclose = (ev) => onClose?.(ev);
  ws.onerror = () => console.warn("websocket error (details follow in the close event)");
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    if (data.type === "prediction") onPrediction?.(data);
    else if (data.type === "status") onStatus?.(data);
    else if (data.type === "error") onServerError?.(data.message);
  };

  return {
    isOpen: () => ws.readyState === WebSocket.OPEN,
    /** Encode the canvas as JPEG and send it as one binary message; onDone(sent: boolean). */
    sendCanvas(canvas, quality, onDone) {
      canvas.toBlob((blob) => {
        const sent = Boolean(blob) && ws.readyState === WebSocket.OPEN;
        if (sent) ws.send(blob);
        onDone?.(sent);
      }, "image/jpeg", quality);
    },
    close() {
      ws.onclose = null; // a deliberate close is not reported as a lost connection
      ws.close();
    },
  };
}
