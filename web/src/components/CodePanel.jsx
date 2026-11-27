import { memo, useEffect, useMemo, useRef } from 'react';

const TOKEN = /(\/\*.*?\*\/|\/\/.*$)|\b(int|if|else|while|for|return|break)\b|\b(-?\d+)\b|([A-Za-z_]\w*)|(&&|\|\||[-+*/%=<>!]=?|\+\+|--)/g;

/** Tiny C highlighter: comments, keywords, numbers, identifiers, operators */
function highlight(text) {
  const out = [];
  let last = 0;
  let m;
  TOKEN.lastIndex = 0;
  while ((m = TOKEN.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const cls = m[1] ? 'tk-comment' : m[2] ? 'tk-keyword' : m[3] ? 'tk-number' : m[4] ? 'tk-ident' : 'tk-op';
    out.push(<span key={m.index} className={cls}>{m[0]}</span>);
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function CodePanel({ lines, focusNode, path, onHoverNode, onSelectNode }) {
  const rendered = useMemo(() => lines.map((l) => highlight(l.text)), [lines]);
  const pathNodes = useMemo(() => new Set(path ? path.nodes : []), [path]);
  const container = useRef(null);

  useEffect(() => {
    if (focusNode == null || !container.current) return;
    const first = container.current.querySelector(`[data-node="${focusNode}"]`);
    first?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [focusNode]);

  if (!lines.length) return <p className="note pad">Code appears once the graph is generated.</p>;

  return (
    <div className="code" ref={container} onMouseLeave={() => onHoverNode(null)}>
      {lines.map((line, i) => {
        const owned = line.node != null;
        const cls = [
          'code-line',
          owned && line.node === focusNode && 'is-focused',
          path && owned && pathNodes.has(line.node) && 'is-path',
          path && owned && !pathNodes.has(line.node) && 'is-dimmed',
        ].filter(Boolean).join(' ');
        return (
          <div
            key={i}
            className={cls}
            data-node={owned ? line.node : undefined}
            onMouseEnter={() => onHoverNode(owned ? line.node : null)}
            onClick={() => owned && onSelectNode((cur) => (cur === line.node ? null : line.node))}
          >
            <span className="code-ln">{i + 1}</span>
            <span className="code-text">{rendered[i]}</span>
          </div>
        );
      })}
    </div>
  );
}

export default memo(CodePanel);
