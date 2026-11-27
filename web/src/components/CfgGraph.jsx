import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { ReactFlow, ReactFlowProvider, useReactFlow } from '@xyflow/react';
import { layout, structureKey } from '../layout.js';
import ForgeNode from './ForgeNode.jsx';
import ForgeEdge from './ForgeEdge.jsx';

const NODE_SIZE = 58;
const nodeTypes = { forge: ForgeNode };
const edgeTypes = { forge: ForgeEdge };

/** Heat level 0..4 from how much of its complexity budget a node uses */
function heatLevel(node) {
  if (!node.maxShtv) return 0;
  const ratio = node.shtv / node.maxShtv;
  return ratio >= 0.85 ? 4 : ratio >= 0.6 ? 3 : ratio >= 0.35 ? 2 : ratio >= 0.12 ? 1 : 0;
}

function Graph({ nodes, edges, focusNode, path, onHover, onSelect }) {
  const key = structureKey(nodes, edges);
  // Layout depends only on the structure, not on hover/selection
  const positions = useMemo(
    () => layout(nodes, edges, { width: NODE_SIZE, height: NODE_SIZE }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [key],
  );

  const pathNodes = useMemo(() => new Set(path ? path.nodes : []), [path]);
  const pathEdges = useMemo(() => {
    const s = new Set();
    if (path) path.nodes.slice(1).forEach((v, i) => s.add(`${path.nodes[i]}-${v}`));
    return s;
  }, [path]);

  const neighbours = useMemo(() => {
    const s = new Set();
    if (focusNode == null) return s;
    edges.forEach((e) => {
      if (e.source === focusNode) s.add(e.target);
      if (e.target === focusNode) s.add(e.source);
    });
    return s;
  }, [edges, focusNode]);

  const rfNodes = useMemo(() => nodes.map((n) => ({
    id: String(n.id),
    type: 'forge',
    position: positions[n.id] || { x: 0, y: 0 },
    // Fixed size: nodes are controlled here, so React Flow's own measurements
    // (delivered through onNodesChange) would never reach them
    width: NODE_SIZE,
    height: NODE_SIZE,
    measured: { width: NODE_SIZE, height: NODE_SIZE },
    draggable: false,
    data: {
      node: n,
      heat: heatLevel(n),
      focused: n.id === focusNode,
      near: neighbours.has(n.id),
      onPath: pathNodes.has(n.id),
      dimmed: (path && !pathNodes.has(n.id)) || (focusNode != null && n.id !== focusNode && !neighbours.has(n.id)),
    },
  })), [nodes, positions, focusNode, neighbours, path, pathNodes]);

  const rfEdges = useMemo(() => edges.map((e) => {
    const back = (positions[e.target]?.y ?? 0) < (positions[e.source]?.y ?? 0);
    const touchesFocus = focusNode != null && (e.source === focusNode || e.target === focusNode);
    const onPath = pathEdges.has(e.id);
    return {
      id: e.id,
      source: String(e.source),
      target: String(e.target),
      sourceHandle: back ? 'back-out' : 'out',
      targetHandle: back ? 'back-in' : 'in',
      type: 'forge',
      data: {
        label: e.label,
        condition: e.condition,
        back,
        onPath,
        active: touchesFocus,
        showCondition: focusNode != null && e.source === focusNode,
        dimmed: (path && !onPath) || (focusNode != null && !touchesFocus),
      },
    };
  }), [edges, positions, focusNode, pathEdges, path]);

  const { fitBounds } = useReactFlow();
  // Set from onInit: before that the pan/zoom engine silently ignores fitBounds
  const [ready, setReady] = useState(false);
  const lastKey = useRef(null);
  useEffect(() => {
    if (!ready || !nodes.length || lastKey.current === key) return;
    lastKey.current = key;
    // Bounds come straight from the layout, so no need to wait for DOM measurement;
    // the right margin leaves room for back edges that bow out of the node box
    const xs = nodes.map((n) => positions[n.id].x);
    const ys = nodes.map((n) => positions[n.id].y);
    const hasBack = rfEdges.some((e) => e.data.back);
    const rect = {
      x: Math.min(...xs),
      y: Math.min(...ys),
      width: Math.max(...xs) - Math.min(...xs) + NODE_SIZE + (hasBack ? 110 : 0),
      height: Math.max(...ys) - Math.min(...ys) + NODE_SIZE,
    };
    // Called directly: requestAnimationFrame never fires in background tabs or headless browsers
    fitBounds(rect, { padding: 0.12 });
  }, [key, nodes, positions, rfEdges, fitBounds, ready]);

  return (
    <ReactFlow
      nodes={rfNodes}
      edges={rfEdges}
      nodeTypes={nodeTypes}
      edgeTypes={edgeTypes}
      onInit={() => setReady(true)}
      nodesConnectable={false}
      nodesDraggable={false}
      elementsSelectable={false}
      minZoom={0.2}
      maxZoom={2.5}
      proOptions={{ hideAttribution: true }}
      onNodeMouseEnter={(_, n) => onHover(Number(n.id))}
      onNodeMouseLeave={() => onHover(null)}
      onNodeClick={(_, n) => onSelect((cur) => (cur === Number(n.id) ? null : Number(n.id)))}
      onPaneClick={() => onSelect(null)}
    />
  );
}

function CfgGraph(props) {
  return (
    <div className="cfg">
      <svg className="defs" aria-hidden="true">
        <defs>
          <marker id="arrow-cold" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#7a6e66" />
          </marker>
          <marker id="arrow-hot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#ff7a3d" />
          </marker>
        </defs>
      </svg>
      <ReactFlowProvider>
        <Graph {...props} />
      </ReactFlowProvider>
    </div>
  );
}

export default memo(CfgGraph);
