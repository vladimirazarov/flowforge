import { memo } from 'react';
import { Handle, Position } from '@xyflow/react';

function kindOf(node) {
  if (node.isEntry) return 'entry';
  if (node.isExit) return 'exit';
  if (node.isLoopHeader) return 'loop';
  if (node.isBranch) return 'if';
  return '';
}

function ForgeNode({ data }) {
  const { node, heat, focused, near, onPath, dimmed } = data;
  const kind = kindOf(node);
  const classes = [
    'fnode', `heat-${heat}`,
    kind && `kind-${kind}`,
    focused && 'is-focused',
    near && 'is-near',
    onPath && 'is-path',
    dimmed && 'is-dimmed',
  ].filter(Boolean).join(' ');

  return (
    <div className={classes}>
      <Handle id="in" type="target" position={Position.Top} isConnectable={false} />
      <Handle id="back-in" type="target" position={Position.Right} isConnectable={false} />
      <span className="fnode-id">{node.id}</span>
      {kind && <span className="fnode-kind">{kind}</span>}
      <Handle id="out" type="source" position={Position.Bottom} isConnectable={false} />
      <Handle id="back-out" type="source" position={Position.Right} isConnectable={false} />
    </div>
  );
}

export default memo(ForgeNode);
