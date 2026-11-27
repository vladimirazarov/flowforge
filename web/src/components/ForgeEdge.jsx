import { memo } from 'react';
import { BaseEdge, EdgeLabelRenderer, getBezierPath } from '@xyflow/react';

const SHORT = { true: 'T', false: 'F', loop: 'loop', exit: 'exit' };

function ForgeEdge({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, data }) {
  const { label, condition, back, onPath, active, showCondition, dimmed } = data;
  const [d, labelX, labelY] = back
    ? backPath(sourceX, sourceY, targetX, targetY)
    : getBezierPath({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, curvature: 0.35 });

  const classes = ['fedge', back && 'is-back', active && 'is-active', onPath && 'is-path', dimmed && 'is-dimmed']
    .filter(Boolean).join(' ');
  const short = SHORT[label];
  const text = showCondition && condition ? condition : short;

  return (
    <g className={classes}>
      {/* Wide translucent underlay = glow; no SVG blur filters (they are what made old versions slow) */}
      <path d={d} className="fedge-glow" />
      <BaseEdge id={id} path={d} className="fedge-core" markerEnd={`url(#arrow-${onPath || active ? 'hot' : 'cold'})`} />
      {onPath && <path d={d} className="fedge-sparks" />}
      {text && (
        <EdgeLabelRenderer>
          <div
            className={`fedge-label ${showCondition ? 'is-condition' : ''} ${dimmed ? 'is-dimmed' : ''} ${onPath ? 'is-path' : ''}`}
            style={{ transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)` }}
          >
            {text}
          </div>
        </EdgeLabelRenderer>
      )}
    </g>
  );
}

/** Back edges leave and enter on the right side and bow outwards */
function backPath(sx, sy, tx, ty) {
  const bow = 46 + Math.min(120, Math.abs(sy - ty) * 0.18);
  const cx = Math.max(sx, tx) + bow;
  const d = `M ${sx} ${sy} C ${cx} ${sy}, ${cx} ${ty}, ${tx} ${ty}`;
  return [d, cx - bow * 0.25, (sy + ty) / 2];
}

export default memo(ForgeEdge);
