import dagre from '@dagrejs/dagre';

/** Top-to-bottom layered layout; returns {id: {x, y}} centre positions */
export function layout(nodes, edges, { width, height, nodesep = 46, ranksep = 40 }) {
  const g = new dagre.graphlib.Graph();
  g.setGraph({ rankdir: 'TB', nodesep, ranksep, marginx: 24, marginy: 24 });
  g.setDefaultEdgeLabel(() => ({}));
  nodes.forEach((n) => g.setNode(String(n.id), { width, height }));
  edges.forEach((e) => g.setEdge(String(e.source), String(e.target)));
  dagre.layout(g);
  const positions = {};
  nodes.forEach((n) => {
    const p = g.node(String(n.id));
    positions[n.id] = { x: p.x - width / 2, y: p.y - height / 2 };
  });
  return positions;
}

/** Stable key so the layout is recomputed only when the structure changes */
export function structureKey(nodes, edges) {
  return `${nodes.map((n) => n.id).join(',')}|${edges.map((e) => e.id).join(',')}`;
}
