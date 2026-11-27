import { memo, useMemo } from 'react';
import { ReactFlow, ReactFlowProvider, Handle, Position } from '@xyflow/react';
import { layout } from '../layout.js';

const W = 112;
const H = 44;

const FragmentNode = memo(({ data }) => (
  <div className={`frag ${data.focused ? 'is-focused' : ''} ${data.isRoot ? 'is-root' : ''}`}>
    <Handle type="target" position={Position.Top} isConnectable={false} />
    <span className="frag-role">{data.role.replace('_', '-').toLowerCase()}</span>
    <span className="frag-entry">at node {data.entry ?? '—'}</span>
    <Handle type="source" position={Position.Bottom} isConnectable={false} />
  </div>
));

const nodeTypes = { frag: FragmentNode };

function ForestGraph({ forest, focusNode, onHoverNode }) {
  const positions = useMemo(
    () => layout(forest.nodes, forest.edges, { width: W, height: H, nodesep: 18, ranksep: 36 }),
    [forest],
  );

  if (!forest.nodes.length) return <p className="note pad">Fragments appear once the graph is generated.</p>;

  const nodes = forest.nodes.map((n) => ({
    id: String(n.id),
    type: 'frag',
    position: positions[n.id],
    width: W,
    height: H,
    measured: { width: W, height: H },
    data: { ...n, focused: n.entry === focusNode },
  }));
  const edges = forest.edges.map((e) => ({
    id: `${e.source}-${e.target}`,
    source: String(e.source),
    target: String(e.target),
    className: 'frag-edge',
  }));

  return (
    <div className="forest">
      <ReactFlowProvider>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          proOptions={{ hideAttribution: true }}
          onNodeMouseEnter={(_, n) => onHoverNode(n.data.entry)}
          onNodeMouseLeave={() => onHoverNode(null)}
        />
      </ReactFlowProvider>
      <p className="forest-note">Nested fragments hang below their parent; top-level fragments run left to right.</p>
    </div>
  );
}

export default memo(ForestGraph);
