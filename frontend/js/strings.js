// All user-facing UI text. The UI is in Thai for its intended users; to add another language, copy this
// object, translate the values, and export the one you want as STRINGS.

export const STRINGS = {
  // Controls
  urlLabel: "WebSocket URL (ค่าเริ่มต้นตั้งได้ใน js/config.js)", // "WebSocket URL (default set in js/config.js)"
  startButton: "เริ่มกล้อง + เชื่อมต่อ", // "Start camera + connect"
  stopButton: "หยุด", // "Stop"

  // Connection state
  notConnected: "ยังไม่เชื่อมต่อ", // "Not connected"
  connecting: "กำลังเชื่อมต่อ...", // "Connecting..."
  connected: "เชื่อมต่อสำเร็จ", // "Connected"
  stopped: "หยุดแล้ว", // "Stopped"
  cameraError: (detail) => `เปิดกล้องไม่ได้: ${detail}`, // "Cannot open camera: ..."
  startFailed: (detail) => `เริ่มไม่สำเร็จ: ${detail}`, // "Could not start: ..."
  serverBusy: "เซิร์ฟเวอร์มีผู้ใช้เต็ม ลองใหม่ภายหลัง", // "Server is full, try again later"
  serverError: "เซิร์ฟเวอร์เกิดข้อผิดพลาด", // "Server error"
  connectionLost: "เชื่อมต่อไม่ได้ / การเชื่อมต่อหลุด (ตรวจ URL, backend และ ALLOWED_ORIGINS)",
  // "Could not connect / connection lost (check the URL, backend and ALLOWED_ORIGINS)"
  serverMessage: (detail) => `เซิร์ฟเวอร์: ${detail}`, // "Server: ..."

  // Recognition display
  ready: "พร้อม", // "Ready"
  waitingForSign: "รอท่ามือ...", // "Waiting for a sign..."
  capturingSign: "กำลังจับท่า...", // "Capturing sign..."
  tryAgain: "ลองอีกครั้ง", // "Try again" (shown for a low-confidence prediction)
  fps: (n) => `${n} fps (ส่งไป server)`, // "... fps (sent to server)"
};
