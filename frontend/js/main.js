// Page wiring: camera capture, frame send loop, and result display.

import { CONFIG } from "./config.js";
import { STRINGS } from "./strings.js";
import { connectInference, defaultWsUrl, fetchConfidenceThreshold } from "./api.js";
import { drawSkeleton } from "./skeleton.js";

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("canvas"); // what the user sees: camera image + skeleton overlay
const ctx = canvas.getContext("2d");
// Frames sent to the server come from a separate, hidden canvas, so the overlay is never part of the
// image MediaPipe analyses.
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");
const barFill = $("barFill");
const barTick = $("barTick");
const barTickLabel = $("barTickLabel");
const label = $("label");
const pctEl = $("pct");
const statusBadge = $("statusBadge");
const fpsText = $("fpsText");
const connState = $("connState");
const serverMsg = $("serverMsg");
const startBtn = $("startBtn");
const stopBtn = $("stopBtn");
const wsUrlInput = $("wsUrl");

// ---- State. `sessionId` changes on every start/stop, so async steps of an old start can tell they
// have been cancelled and must not touch the page. ----
let sessionId = 0;
let conn = null;
let stream = null;
let tickTimer = null;
let connectTimer = null;
let latestLandmarks = null;
let awaitingReplySince = 0; // performance.now() of the frame still waiting for its reply, 0 = none
let displayUntil = 0;
let sentCount = 0;
let lastFpsTime = performance.now();
let serverMsgTimer = null;

// ---- Display helpers ----
function setThresholdMarker(threshold) {
  const pct = threshold * 100;
  barTick.style.left = pct + "%";
  barTickLabel.style.left = pct + "%";
  barTickLabel.textContent = Math.round(pct) + "%";
}

function setConnState(text, cls = "") {
  connState.textContent = text;
  connState.className = cls;
}

function showServerMessage(text) {
  serverMsg.textContent = text;
  clearTimeout(serverMsgTimer);
  serverMsgTimer = setTimeout(() => { serverMsg.textContent = ""; }, CONFIG.SERVER_MESSAGE_MS);
}

function showWaiting(text) {
  label.style.color = "#999";
  label.textContent = text;
  barFill.style.width = "0%";
  barFill.style.background = "#555";
  pctEl.textContent = "0.0%";
}

function showResult(className, confidence, isConfident) {
  label.style.color = isConfident ? "#fff" : "#bbb";
  label.textContent = isConfident ? className : STRINGS.tryAgain;
  barFill.style.width = Math.min(confidence * 100, 100) + "%";
  barFill.style.background = isConfident ? "#2a78d6" : "#888";
  pctEl.textContent = (confidence * 100).toFixed(1) + "%";
}

function closeMessage(ev) {
  if (ev.code === 1013) return STRINGS.serverBusy;
  if (ev.code === 1011) return STRINGS.serverError;
  return STRINGS.connectionLost;
}

// ---- Send loop: draw every tick, but keep at most one frame waiting for the server's reply ----
function tick() {
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  drawSkeleton(ctx, latestLandmarks);

  const now = performance.now();
  if (awaitingReplySince && now - awaitingReplySince > CONFIG.REPLY_TIMEOUT_MS) awaitingReplySince = 0;
  if (!awaitingReplySince && conn?.isOpen()) {
    awaitingReplySince = now;
    captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    conn.sendCanvas(captureCanvas, CONFIG.JPEG_QUALITY, (sent) => {
      if (sent) sentCount++;
      else awaitingReplySince = 0;
    });
  }

  if (now - lastFpsTime >= 1000) {
    fpsText.textContent = STRINGS.fps(sentCount);
    sentCount = 0;
    lastFpsTime = now;
  }
}

// ---- Start / stop ----
function releaseResources() {
  clearInterval(tickTimer);
  tickTimer = null;
  clearTimeout(connectTimer);
  connectTimer = null;
  conn?.close();
  conn = null;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  latestLandmarks = null;
  awaitingReplySince = 0;
}

function stop(message = STRINGS.stopped, cls = "") {
  sessionId++;
  releaseResources();
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatusBadge(STRINGS.ready, false);
  fpsText.textContent = "-- fps";
  setConnState(message, cls);
}

function setStatusBadge(text, ok) {
  statusBadge.textContent = text;
  statusBadge.className = ok ? "ok" : "";
}

async function start() {
  const id = ++sessionId;
  const cancelled = () => id !== sessionId;
  startBtn.disabled = true; // immediately, so a double click can't start two sessions
  stopBtn.disabled = false;
  setConnState(STRINGS.connecting);

  let cameraStream;
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { width: CONFIG.CAMERA_WIDTH, height: CONFIG.CAMERA_HEIGHT },
      audio: false,
    });
  } catch (err) {
    if (!cancelled()) stop(STRINGS.cameraError(err.message), "bad");
    return;
  }
  if (cancelled()) {
    cameraStream.getTracks().forEach((t) => t.stop());
    return;
  }
  stream = cameraStream;

  try {
    video.srcObject = stream;
    await video.play();
    if (cancelled()) return;
    canvas.width = captureCanvas.width = video.videoWidth || CONFIG.CAMERA_WIDTH;
    canvas.height = captureCanvas.height = video.videoHeight || CONFIG.CAMERA_HEIGHT;

    const url = wsUrlInput.value.trim();
    const threshold = await fetchConfidenceThreshold(url);
    if (cancelled()) return;
    setThresholdMarker(threshold);

    conn = connectInference(url, {
      onOpen: () => {
        if (cancelled()) return;
        clearTimeout(connectTimer);
        setConnState(STRINGS.connected, "ok");
        tickTimer = setInterval(tick, CONFIG.SEND_INTERVAL_MS);
      },
      onClose: (ev) => {
        if (!cancelled()) stop(closeMessage(ev), "bad");
      },
      onPrediction: (data) => {
        showResult(data.class_name, data.confidence, data.is_confident);
        displayUntil = performance.now() + CONFIG.DISPLAY_HOLD_MS;
      },
      onStatus: (data) => {
        awaitingReplySince = 0;
        const recording = data.state === "recording";
        if (performance.now() >= displayUntil) {
          showWaiting(recording ? STRINGS.capturingSign : STRINGS.waitingForSign);
        }
        setStatusBadge(recording ? STRINGS.capturingSign : STRINGS.ready, false);
        latestLandmarks = data.landmarks || null;
      },
      onServerError: (message) => {
        awaitingReplySince = 0;
        console.error("server error:", message);
        showServerMessage(STRINGS.serverMessage(message));
      },
    });
    // A proxy in front of a stopped backend may neither accept nor refuse the connection: don't wait forever.
    connectTimer = setTimeout(() => {
      if (!cancelled() && !conn?.isOpen()) stop(STRINGS.connectionLost, "bad");
    }, CONFIG.CONNECT_TIMEOUT_MS);
  } catch (err) {
    // e.g. video.play() rejected or the WebSocket URL is invalid
    if (!cancelled()) stop(STRINGS.startFailed(err.message), "bad");
  }
}

// ---- Initial page state ----
$("urlLabel").textContent = STRINGS.urlLabel;
startBtn.textContent = STRINGS.startButton;
stopBtn.textContent = STRINGS.stopButton;
setConnState(STRINGS.notConnected);
setStatusBadge(STRINGS.ready, false);
showWaiting(STRINGS.waitingForSign);
wsUrlInput.value = defaultWsUrl();
setThresholdMarker(CONFIG.DEFAULT_CONFIDENCE_THRESHOLD);

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", () => stop());
window.addEventListener("pagehide", () => releaseResources());
