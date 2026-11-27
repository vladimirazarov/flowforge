import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from './api.js';
import Sidebar from './components/Sidebar.jsx';
import CfgGraph from './components/CfgGraph.jsx';
import SidePanel from './components/SidePanel.jsx';
import Metrics from './components/Metrics.jsx';

const EMPTY = {
  stage: null, stages: ['generate', 'paths', 'conditions', 'operations'],
  settings: { seed: 1, complexity: 2, criterion: 'NC' },
  nodes: [], edges: [], forest: { nodes: [], edges: [] }, code: [], paths: [], parameters: [],
  metrics: { cc: 0, shtv: 0, max_shtv: 0, nodes: 0, edges: 0 },
};

export default function App() {
  const [state, setState] = useState(EMPTY);
  const [settings, setSettings] = useState(EMPTY.settings);
  const [busy, setBusy] = useState(null);
  const [error, setError] = useState(null);
  const [hoverNode, setHoverNode] = useState(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [selectedPath, setSelectedPath] = useState(null);
  const [tab, setTab] = useState('code');

  const apply = useCallback((next) => {
    setState(next);
    setError(null);
    setSelectedPath((id) => (next.paths.some((p) => p.path_id === id) ? id : null));
    setSelectedNode((id) => (next.nodes.some((n) => n.id === id) ? id : null));
  }, []);

  const run = useCallback(async (label, action) => {
    setBusy(label);
    try {
      apply(await action());
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(null);
    }
  }, [apply]);

  useEffect(() => {
    api.state()
      .then((s) => {
        apply(s);
        if (s.stage) setSettings(s.settings);
        // Deep links like #path=3 or #node=8&tab=code open a specific view
        const params = new URLSearchParams(window.location.hash.slice(1));
        if (params.has('path')) setSelectedPath(Number(params.get('path')));
        if (params.has('node')) setSelectedNode(Number(params.get('node')));
        if (params.has('tab')) setTab(params.get('tab'));
      })
      .catch((e) => setError(e.message));
  }, [apply]);

  const actions = useMemo(() => ({
    reset: () => run('reset', () => api.reset(settings)),
    forge: () => run('forge', () => api.runAll(settings)),
    stage: (name) => run(name, () => api.stage(name)),
  }), [run, settings]);

  const path = useMemo(
    () => state.paths.find((p) => p.path_id === selectedPath) || null,
    [state.paths, selectedPath],
  );
  const focusNode = hoverNode ?? selectedNode;

  return (
    <div className="app">
      <Sidebar
        state={state}
        settings={settings}
        onSettings={setSettings}
        actions={actions}
        busy={busy}
        focusNode={state.nodes.find((n) => n.id === focusNode) || null}
      />
      <main className="canvas">
        {busy && <div className="progress" aria-label="Working" />}
        <Metrics state={state} />
        <CfgGraph
          nodes={state.nodes}
          edges={state.edges}
          focusNode={focusNode}
          path={path}
          onHover={setHoverNode}
          onSelect={setSelectedNode}
        />
        {state.nodes.length === 0 && !busy && (
          <div className="empty">
            <div className="empty-glow" />
            <h2>Nothing on the anvil</h2>
            <p>Generate a control flow graph, its C code and test inputs in one go.</p>
            <button className="btn btn-primary" onClick={actions.forge}>Forge a program</button>
          </div>
        )}
        {error && (
          <div className="toast" role="alert">
            <span>{error}</span>
            <button className="toast-close" onClick={() => setError(null)} aria-label="Dismiss">×</button>
          </div>
        )}
      </main>
      <SidePanel
        state={state}
        tab={tab}
        onTab={setTab}
        focusNode={focusNode}
        path={path}
        selectedPath={selectedPath}
        onSelectPath={setSelectedPath}
        onHoverNode={setHoverNode}
        onSelectNode={setSelectedNode}
      />
    </div>
  );
}
