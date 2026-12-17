// Frontend settings: the only file to edit when pointing the UI at a different backend.

export const CONFIG = {
  // WebSocket endpoint of the backend.
  //   "" (empty)  -> same origin as this page: ws(s)://<this host>/ws/infer
  //                  (use this behind nginx / Caddy, which proxy /ws/infer to the backend)
  //   full URL    -> e.g. "ws://localhost:8000/ws/infer" when serving this folder on its own port
  BACKEND_WS_URL: "",

  // Fallback only: the real value is read from the backend's GET /health at startup.
  DEFAULT_CONFIDENCE_THRESHOLD: 0.7,

  // Upper limit on the send rate (~11 fps). A new frame is only sent once the server has answered the
  // previous one, so a slow server automatically receives fewer frames instead of building a backlog.
  SEND_INTERVAL_MS: 90,
  REPLY_TIMEOUT_MS: 2000, // stop waiting for a lost reply after this long and send again
  HEALTH_TIMEOUT_MS: 3000, // give up on GET /health after this long and use the fallback threshold
  CONNECT_TIMEOUT_MS: 5000, // give up if the WebSocket hasn't opened after this long
  JPEG_QUALITY: 0.85,
  CAMERA_WIDTH: 640,
  CAMERA_HEIGHT: 480,
  DISPLAY_HOLD_MS: 2000, // keep a prediction on screen this long
  SERVER_MESSAGE_MS: 3000, // how long a server error message stays visible
};
