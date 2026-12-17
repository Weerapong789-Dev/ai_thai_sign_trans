// Draws the pose / hand landmarks the server sends back (normalised 0-1 x,y) onto a canvas.

// Standard MediaPipe landmark connections (fixed, independent of the frame).
const POSE_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],
  [11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
  [12,14],[14,16],[16,18],[16,20],[16,22],[18,20],
  [11,23],[12,24],[23,24],
  [23,25],[25,27],[27,29],[27,31],[29,31],
  [24,26],[26,28],[28,30],[28,32],[30,32],
];
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17],
];
const SKELETON_COLORS = { pose: "#2a78d6", left_hand: "#1baf7a", right_hand: "#eb6834" };

function drawPart(ctx, points, connections, color) {
  if (!points) return;
  const { width: w, height: h } = ctx.canvas;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [a, b] of connections) {
    if (!points[a] || !points[b]) continue;
    ctx.moveTo(points[a][0] * w, points[a][1] * h);
    ctx.lineTo(points[b][0] * w, points[b][1] * h);
  }
  ctx.stroke();

  ctx.fillStyle = color;
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(p[0] * w, p[1] * h, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

export function drawSkeleton(ctx, landmarks) {
  if (!landmarks) return;
  drawPart(ctx, landmarks.pose, POSE_CONNECTIONS, SKELETON_COLORS.pose);
  drawPart(ctx, landmarks.left_hand, HAND_CONNECTIONS, SKELETON_COLORS.left_hand);
  drawPart(ctx, landmarks.right_hand, HAND_CONNECTIONS, SKELETON_COLORS.right_hand);
}
