import CodePanel from './CodePanel.jsx';
import PathsPanel from './PathsPanel.jsx';
import ForestGraph from './ForestGraph.jsx';

const TABS = [['code', 'Code'], ['paths', 'Test paths'], ['forest', 'Fragments']];

export default function SidePanel({ state, tab, onTab: setTab, focusNode, path, selectedPath, onSelectPath, onHoverNode, onSelectNode }) {
  const counts = { code: null, paths: state.paths.length || null, forest: state.forest.nodes.length || null };

  return (
    <aside className="panel">
      <nav className="tabs" role="tablist">
        {TABS.map(([id, name]) => (
          <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? 'on' : ''} onClick={() => setTab(id)}>
            {name}
            {counts[id] != null && <span className="tab-count">{counts[id]}</span>}
          </button>
        ))}
      </nav>
      <div className="panel-body">
        {tab === 'code' && (
          <CodePanel lines={state.code} focusNode={focusNode} path={path} onHoverNode={onHoverNode} onSelectNode={onSelectNode} />
        )}
        {tab === 'paths' && (
          <PathsPanel
            paths={state.paths}
            parameters={state.parameters}
            selected={selectedPath}
            onSelect={onSelectPath}
          />
        )}
        {tab === 'forest' && <ForestGraph forest={state.forest} focusNode={focusNode} onHoverNode={onHoverNode} />}
      </div>
    </aside>
  );
}
