import { Scene3D, HL_SELECTED, HL_UPSTREAM, HL_DOWNSTREAM, HL_PATH } from './scene3d';
import { RGB, regionColor, rgbToHex, heatColor, EVENT_COLORS } from './colors';
import { drawLineChart, drawHiddenBars, drawHBarChart } from './charts';
import type {
  SnapshotMsg,
  DeltaMsg,
  CellDetails,
  PathwayResult,
  Metrics,
  MetricsHistoryPoint,
  EventItem,
  RegionBundles,
  LesionCase,
} from './types';

// ---------- typed DOM helpers ----------
function $<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing DOM element #${id}`);
  return el as T;
}
const div = (id: string) => $<HTMLDivElement>(id);
const btn = (id: string) => $<HTMLButtonElement>(id);
const sel = (id: string) => $<HTMLSelectElement>(id);
const inp = (id: string) => $<HTMLInputElement>(id);
const cv = (id: string) => $<HTMLCanvasElement>(id);

function numIn(id: string, fallback = 0): number {
  const v = Number(inp(id).value);
  return Number.isFinite(v) ? v : fallback;
}
function intIn(id: string, fallback = 0): number {
  const v = Math.round(numIn(id, fallback));
  return Number.isFinite(v) ? v : fallback;
}
function fmt(v: number | undefined | null, digits = 3): string {
  if (v === undefined || v === null || !Number.isFinite(Number(v))) return '—';
  return Number(v).toFixed(digits);
}
function fmtInt(v: number | undefined | null): string {
  if (v === undefined || v === null || !Number.isFinite(Number(v))) return '—';
  return Math.round(Number(v)).toLocaleString();
}

const ALL_EVENT_TYPES = [
  'synapse_creation', 'synapse_pruning', 'weight_change', 'stimulation',
  'task_transition', 'lesion', 'cell_birth', 'cell_death', 'checkpoint',
  'numerical_warning', 'command', 'phase_transition', 'snapshot', 'eval', 'control',
];

// ---------- app state ----------
let currentFps = 0;

const store = {
  nAlloc: 0,
  positions: new Float32Array(0),
  regionId: new Int32Array(0),
  alive: new Uint8Array(0),
  alpha: new Float32Array(0),
  activation: new Float32Array(0),
  cellClass: new Uint8Array(0),
  engineKind: 'legacy',
  regionNames: [] as string[],
  regionCentroids: [] as number[][],
  visibleRegions: new Set<number>(),
  step: 0,
  running: false,
  geometryVersion: -1,
  stateEpoch: -1,
  synRev: -1,
  metrics: null as Metrics | null,
  history: [] as MetricsHistoryPoint[],
  synapses: [] as number[][],
  ghosts: new Map<number, { s: number; d: number; expiry: number; duration: number }>(),
  geomPairs: [] as number[][],
  bundles: null as RegionBundles | null,
  eventsList: [] as EventItem[],
  seenSeq: new Set<number>(),
  lastSeq: 0,
  clearedBeforeSeq: 0,
  selectedId: null as number | null,
  pathTargetId: null as number | null,
  cellDetails: null as CellDetails | null,
  pathResult: null as PathwayResult | null,
  pointHighlights: new Map<number, number>(),
  hlGroups: [] as { edges: number[][]; color: RGB }[],
  savedSnapshots: [] as string[],
  enabledEventTypes: new Set<string>(ALL_EVENT_TYPES),
  dirtyPoints: true,
  dirtyLines: true,
  dirtyGhosts: true,
  dirtyHighlights: true,
  dirtyBundles: true,
  dirtyUI: true,
};

const scene = new Scene3D(div('viewport'));
let ws: WebSocket | null = null;
let wsConnected = false;
let reconnectDelay = 800;
let reconnectTimer: number | null = null;
let toastTimer: number | null = null;
let synFetchInFlight = false;
let synFetchAgain = false;
let lastSynFetchTime = 0;

// ---------- helpers ----------
function showToast(message: string, ok = false, durationMs = 4500): void {
  const t = div('toast');
  t.textContent = message;
  t.classList.toggle('ok', ok);
  t.classList.remove('hidden');
  if (toastTimer !== null) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => t.classList.add('hidden'), durationMs);
}

async function httpJSON<T = any>(url: string, method = 'GET', body?: any): Promise<T> {
  const resp = await fetch(url, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await resp.json();
  if (!resp.ok && data && data.ok === undefined) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  if (!resp.ok && data && data.ok === false) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data as T;
}

function sendCommand(cmd: Record<string, any>, onResult?: (r: any) => void): void {
  if (ws && wsConnected && ws.readyState === WebSocket.OPEN) {
    const reqId = `c_${Date.now()}_${Math.floor(Math.random() * 10000)}`;
    (cmdCallbacks as Map<string, (r: any) => void>).set(reqId, (r) => {
      if (onResult) onResult(r);
      else if (!r.ok) showToast(`Command ${cmd.type} failed: ${r.error}`);
    });
    ws.send(JSON.stringify({ type: 'command', command: cmd, request_id: reqId }));
  } else {
    httpJSON('/api/command', 'POST', cmd)
      .then((r) => {
        if (onResult) onResult(r);
        else showToast(`${cmd.type} OK`, true, 1800);
      })
      .catch((e) => showToast(`Command ${cmd.type} failed: ${String(e.message || e)}`));
  }
}
const cmdCallbacks = new Map<string, (r: any) => void>();

function setPill(id: string, text: string, cls: string): void {
  const el = $(id);
  el.textContent = text;
  el.className = `pill ${cls}`;
}

// ---------- events ----------
function mergeEvents(evs: EventItem[] | undefined): void {
  if (!evs || evs.length === 0) return;
  for (const e of evs) {
    if (e.seq <= store.clearedBeforeSeq) continue;
    if (store.seenSeq.has(e.seq)) continue;
    store.seenSeq.add(e.seq);
    store.eventsList.push(e);
    if (e.seq > store.lastSeq) store.lastSeq = e.seq;
  }
  if (store.eventsList.length > 4000) {
    store.eventsList = store.eventsList.slice(-3000);
    store.seenSeq = new Set(store.eventsList.map((e) => e.seq));
  }
  store.dirtyUI = true;
}

async function catchUpEvents(): Promise<void> {
  try {
    const res = await httpJSON<{ events: EventItem[]; latest_event_seq: number }>(
      `/api/events?since_seq=${store.lastSeq}&limit=5000`,
    );
    mergeEvents(res.events);
    store.lastSeq = Math.max(store.lastSeq, res.latest_event_seq);
  } catch {
    // ignore transient network failure; next snapshot/delta resyncs
  }
}

// ---------- region UI construction ----------
let lastRegionKey = '';
function ensureRegionUI(names: string[]): void {
  const key = names.join('|');
  if (key === lastRegionKey) return;
  const prevVisible = new Set(store.visibleRegions);
  const firstInit = store.visibleRegions.size === 0;
  store.visibleRegions = new Set();
  if (firstInit) {
    for (let i = 0; i < names.length; i++) store.visibleRegions.add(i);
  } else {
    for (const i of Array.from(prevVisible)) if (i >= 0 && i < names.length) store.visibleRegions.add(i);
    if (store.visibleRegions.size === 0) for (let i = 0; i < names.length; i++) store.visibleRegions.add(i);
  }
  lastRegionKey = key;

  // Region chips
  const rc = div('region-toggles');
  rc.innerHTML = '';
  names.forEach((name, i) => {
    const chip = document.createElement('div');
    chip.className = 'region-chip' + (store.visibleRegions.has(i) ? '' : ' off');
    chip.dataset.regionIdx = String(i);
    chip.title = `Click to toggle ${name} visibility (isolate by turning others off)`;
    const sw = document.createElement('span');
    sw.className = 'swatch';
    sw.style.background = rgbToHex(regionColor(i, names.length));
    const lbl = document.createElement('span');
    lbl.textContent = name;
    chip.appendChild(sw);
    chip.appendChild(lbl);
    chip.addEventListener('click', (ev) => {
      const idx = Number(chip.dataset.regionIdx);
      if (ev.shiftKey) {
        store.visibleRegions = new Set([idx]);
      } else {
        if (store.visibleRegions.has(idx)) store.visibleRegions.delete(idx);
        else store.visibleRegions.add(idx);
      }
      syncRegionChipClasses();
      onViewFilterChanged();
    });
    rc.appendChild(chip);
  });

  // Region dropdowns (src/dst filter keep Any option)
  const fillRegSelect = (el: HTMLSelectElement, includeAny: boolean, defaultVal?: string) => {
    const old = defaultVal !== undefined ? defaultVal : el.value;
    el.innerHTML = '';
    if (includeAny) {
      const o = document.createElement('option');
      o.value = '-1';
      o.textContent = 'Any region';
      el.appendChild(o);
    }
    names.forEach((n, i) => {
      const o = document.createElement('option');
      o.value = String(i);
      o.textContent = n;
      el.appendChild(o);
    });
    if (old && Array.from(el.options).some((o) => o.value === old)) el.value = old;
  };
  fillRegSelect(sel('sel-src-region'), true, '-1');
  fillRegSelect(sel('sel-dst-region'), true, '-1');
  fillRegSelect(sel('sel-stim-region'), false, '0');
  fillRegSelect(sel('sel-les-region'), false, '0');
  fillRegSelect(sel('sel-les-srcreg'), false, '0');
  fillRegSelect(sel('sel-les-dstreg'), false, '1');

  store.dirtyLines = true;
}

function syncRegionChipClasses(): void {
  const chips = div('region-toggles').querySelectorAll('.region-chip');
  chips.forEach((ch) => {
    const el = ch as HTMLElement;
    const idx = Number(el.dataset.regionIdx);
    el.classList.toggle('off', !store.visibleRegions.has(idx));
  });
}

// ---------- snapshots & deltas ----------
function applySnapshot(msg: SnapshotMsg): void {
  store.nAlloc = msg.n_allocated;
  store.positions = new Float32Array(msg.n_allocated * 3);
  for (let i = 0; i < msg.n_allocated; i++) {
    store.positions[3 * i] = msg.positions[i][0];
    store.positions[3 * i + 1] = msg.positions[i][1];
    store.positions[3 * i + 2] = msg.positions[i][2];
  }
  store.regionId = Int32Array.from(msg.region_id);
  store.alive = Uint8Array.from(msg.alive);
  store.alpha = Float32Array.from(msg.alpha);
  store.activation = Float32Array.from(msg.activation);
  store.engineKind = msg.engine_kind || 'legacy';
  store.cellClass = msg.cell_class && msg.cell_class.length === msg.n_allocated ? Uint8Array.from(msg.cell_class) : new Uint8Array(msg.n_allocated);
  store.regionNames = msg.region_names;
  store.regionCentroids = msg.region_centroids || store.regionCentroids;
  store.step = msg.step;
  store.running = msg.running;
  store.geometryVersion = msg.geometry_version;
  store.stateEpoch = msg.state_epoch;
  store.synRev = msg.synapses_revision;
  store.metrics = { ...msg.metrics };
  store.history = msg.metrics_history || [];

  ensureRegionUI(msg.region_names);
  mergeEvents(msg.events);
  store.lastSeq = Math.max(store.lastSeq, msg.latest_event_seq);
  if (msg.events_truncated) void catchUpEvents();

  syncControlFlags(msg.plasticity_enabled, msg.structural_enabled, msg.online_learning_enabled, msg.running, msg.speed);

  if (msg.synapses) {
    store.synapses = msg.synapses.edges;
    store.dirtyLines = true;
    updateSynLabel(msg.synapses);
  }
  // Always sync drawn edges with current UI filters on snapshot
  void refreshSynapses();
  store.savedSnapshots = msg.saved_snapshots || [];
  updateSnapshotDropdown();

  store.dirtyPoints = true;
  store.dirtyGhosts = true;
  store.dirtyHighlights = true;
  store.dirtyBundles = true;
  store.dirtyUI = true;

  void refreshBundles();
  if (store.selectedId !== null) {
    if (store.selectedId >= store.nAlloc) {
      store.selectedId = null;
      store.cellDetails = null;
      renderInspector();
    } else {
      void fetchCellDetails(store.selectedId);
    }
  }
}

function applyDelta(msg: DeltaMsg): void {
  if (store.stateEpoch !== -1 && msg.state_epoch !== store.stateEpoch) {
    void resyncSnapshot();
    return;
  }
  if (msg.step < store.step || (msg.geometry_version !== store.geometryVersion && msg.geometry_version !== -1)) {
    void resyncSnapshot();
    return;
  }
  store.stateEpoch = msg.state_epoch;
  store.step = msg.step;
  store.running = msg.running;
  store.metrics = store.metrics ? { ...store.metrics, ...msg.metrics } : msg.metrics;

  if (msg.activation && msg.activation.length === store.nAlloc) {
    for (let i = 0; i < store.nAlloc; i++) store.activation[i] = msg.activation[i];
  }
  if (msg.alpha && msg.alpha.length === store.nAlloc) {
    for (let i = 0; i < store.nAlloc; i++) store.alpha[i] = msg.alpha[i];
  }

  mergeEvents(msg.events);
  if (msg.events_truncated) void catchUpEvents();
  else if (msg.events && msg.events.length > 0) store.lastSeq = Math.max(store.lastSeq, msg.events[msg.events.length - 1].seq);

  if (msg.metrics_point) {
    const pt = msg.metrics_point;
    if (!store.history.length || store.history[store.history.length - 1].step !== pt.step) {
      store.history.push(pt);
      if (store.history.length > 800) store.history = store.history.slice(-800);
    }
  }

  const dur = Math.max(10, intIn('inp-ghost-steps', 250));
  for (const pair of msg.pruned_edges || []) {
    const key = pair[0] * 10000000 + pair[1];
    store.ghosts.set(key, { s: pair[0], d: pair[1], expiry: msg.step + dur, duration: dur });
  }
  if (store.ghosts.size > 25000) {
    const keys = Array.from(store.ghosts.keys()).slice(0, store.ghosts.size - 20000);
    for (const k of keys) store.ghosts.delete(k);
  }
  store.dirtyGhosts = store.dirtyGhosts || (msg.pruned_edges && msg.pruned_edges.length > 0);

  if (msg.synapses_revision !== store.synRev) {
    scheduleSynRefresh();
  }
  syncControlFlags(msg.plasticity_enabled, msg.structural_enabled, msg.online_learning_enabled, msg.running, msg.speed);
  store.dirtyPoints = true;
  store.dirtyGhosts = true;
  store.dirtyUI = true;
}

let resyncInFlight = false;
async function resyncSnapshot(): Promise<void> {
  if (resyncInFlight) return;
  resyncInFlight = true;
  try {
    const snap = await httpJSON<SnapshotMsg>('/api/snapshot?synapses=true&max_edges=20000');
    applySnapshot(snap);
  } catch (e) {
    showToast(`Snapshot resync failed: ${String((e as Error).message)}`);
  } finally {
    resyncInFlight = false;
  }
}

function syncControlFlags(plas: boolean, struct: boolean, online: boolean, running: boolean, speed: number): void {
  inp('chk-plasticity').checked = plas;
  inp('chk-structural').checked = struct;
  inp('chk-online-learn').checked = online;
  btn('btn-play').textContent = running ? 'Pause' : 'Start';
  btn('btn-play').className = running ? 'btn btn-primary' : 'btn';
  const sp = sel('sel-speed');
  if (document.activeElement !== sp) {
    const sv = String(speed);
    if (Array.from(sp.options).some((o) => o.value === sv)) sp.value = sv;
  }
  const m = store.metrics;
  if (m) {
    $('phase-badge').textContent = m.phase || store.metrics?.phase || 'mature';
    $('phase-badge').className = m.phase === 'developing' ? 'pill pill-warn' : 'pill pill-phase';
    const cp = m.curriculum_phase as string | undefined;
    const tp = m.task_phase as string | undefined;
    const cb = $('curriculum-badge');
    if (typeof cp === 'string' && cp.length > 0) {
      cb.textContent = tp ? `${cp} · ${tp}` : cp;
      cb.classList.remove('hidden');
    } else {
      cb.textContent = '';
      cb.classList.add('hidden');
    }
    const mRec = m as unknown as Record<string, unknown>;
    const dash = mRec.curriculum_dashboard as Record<string, unknown> | undefined;
    const db = $('longrun-dash-badge');
    if (dash && typeof dash === 'object') {
      const ckTick = dash.last_verified_checkpoint_tick;
      const eCnt = dash.edge_count;
      const bTot = dash.synapses_created_total;
      const pTot = dash.synapses_pruned_total;
      const ckTxt = typeof ckTick === 'number' ? `ckpt ${ckTick}` : 'no auto ckpt';
      db.textContent = `life E ${typeof eCnt === 'number' ? eCnt : 0} · +${typeof bTot === 'number' ? bTot : 0}/-${typeof pTot === 'number' ? pTot : 0} · ${ckTxt}`;
      db.classList.remove('hidden');
    } else {
      db.textContent = '';
      db.classList.add('hidden');
    }
  }
}

// ---------- synapse filtering ----------
function onViewFilterChanged(): void {
  store.dirtyPoints = true;
  store.dirtyLines = true;
  store.dirtyGhosts = true;
  scheduleSynRefresh(true);
  if (inp('chk-show-geom').checked) void refreshGeomEdges();
  store.dirtyBundles = true;
}

function updateSynLabel(data: { matched_edges?: number; total_synapses?: number; sampled?: boolean; edges?: number[][] }): void {
  const shown = data.edges ? data.edges.length : 0;
  const matched = data.matched_edges !== undefined ? fmtInt(data.matched_edges) : '—';
  const total = data.total_synapses !== undefined ? fmtInt(data.total_synapses) : '—';
  $('lbl-syn-count').textContent = `Drawn ${fmtInt(shown)} · matched ${matched} of ${total}${data.sampled ? ' (sampled)' : ''}`;
}

function scheduleSynRefresh(immediate = false): void {
  const now = performance.now();
  if (!immediate && now - lastSynFetchTime < 280) {
    if (!synFetchAgain) {
      synFetchAgain = true;
      window.setTimeout(() => {
        synFetchAgain = false;
        void refreshSynapses();
      }, 280 - (now - lastSynFetchTime) + 20);
    }
    return;
  }
  void refreshSynapses();
}

async function refreshSynapses(): Promise<void> {
  if (synFetchInFlight) {
    synFetchAgain = true;
    return;
  }
  synFetchInFlight = true;
  lastSynFetchTime = performance.now();
  try {
    const params = new URLSearchParams();
    params.set('max_edges', String(Math.min(200000, intIn('rng-max-edges', 20000))));
    if (store.visibleRegions.size < store.regionNames.length) {
      params.set('region_ids', JSON.stringify(Array.from(store.visibleRegions)));
    }
    const sr = Number(sel('sel-src-region').value);
    const dr = Number(sel('sel-dst-region').value);
    if (sr >= 0) params.set('src_region', String(sr));
    if (dr >= 0) params.set('dst_region', String(dr));
    params.set('min_abs_weight', String(Math.max(0, numIn('inp-min-w', 0))));
    params.set('min_activity', String(Math.max(0, numIn('inp-min-act', 0))));
    params.set('min_degree', String(Math.max(0, numIn('inp-min-deg', 0))));
    const res = await httpJSON<any>(`/api/synapses?${params.toString()}`);
    store.synapses = res.edges || [];
    store.synRev = res.synapses_revision;
    updateSynLabel(res);
    store.dirtyLines = true;
  } catch (e) {
    showToast(`Synapse fetch failed: ${String((e as Error).message)}`);
  } finally {
    synFetchInFlight = false;
    if (synFetchAgain) {
      synFetchAgain = false;
      void refreshSynapses();
    }
  }
}

async function refreshGeomEdges(): Promise<void> {
  if (!inp('chk-show-geom').checked) {
    scene.setGeomEdges([], store.positions, store.nAlloc, false);
    return;
  }
  try {
    const res = await httpJSON<{ edges: number[][] }>('/api/geometry_edges?max_edges=12000');
    store.geomPairs = res.edges || [];
    scene.setGeomEdges(store.geomPairs, store.positions, store.nAlloc, true);
  } catch {
    // non-fatal debug layer
  }
}

async function refreshBundles(): Promise<void> {
  try {
    store.bundles = await httpJSON<RegionBundles>('/api/bundles');
    store.regionCentroids = store.bundles.centroids;
    store.dirtyBundles = true;
  } catch {
    // non-fatal
  }
}

// ---------- WebSocket ----------
function connectWs(): void {
  if (reconnectTimer !== null) {
    window.clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${location.host}/ws`;
  setPill('conn-status', 'connecting', 'pill-warn');
  try {
    ws = new WebSocket(url);
  } catch {
    scheduleReconnect();
    return;
  }
  ws.onopen = () => {
    wsConnected = true;
    reconnectDelay = 800;
    setPill('conn-status', 'connected', 'pill-ok');
    if (ws) ws.send(JSON.stringify({ type: 'get_snapshot' }));
  };
  ws.onmessage = (ev) => {
    let msg: any;
    try {
      msg = JSON.parse(ev.data as string);
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'snapshot') applySnapshot(msg as SnapshotMsg);
    else if (msg.type === 'delta') applyDelta(msg as DeltaMsg);
    else if (msg.type === 'command_result') {
      const reqId = msg.request_id;
      if (reqId && cmdCallbacks.has(reqId)) {
        const cb = cmdCallbacks.get(reqId)!;
        cmdCallbacks.delete(reqId);
        cb(msg);
      } else if (!msg.ok && msg.error) {
        showToast(`Command rejected: ${msg.error}`);
      }
    }
  };
  ws.onclose = () => {
    wsConnected = false;
    setPill('conn-status', 'reconnecting', 'pill-warn');
    scheduleReconnect();
  };
  ws.onerror = () => {
    try {
      ws?.close();
    } catch {
      // ignore
    }
  };
}

function scheduleReconnect(): void {
  if (reconnectTimer !== null) return;
  reconnectTimer = window.setTimeout(() => {
    reconnectTimer = null;
    connectWs();
  }, reconnectDelay);
  reconnectDelay = Math.min(reconnectDelay * 1.5, 6000);
}

// ---------- pathways & selection ----------
async function selectCell(id: number): Promise<void> {
  if (id < 0 || id >= store.nAlloc) return;
  store.selectedId = id;
  const rIdx = store.regionId[id];
  const rName = store.regionNames[rIdx] || String(rIdx);
  $('lbl-selection').textContent = `Selected cell #${id} (${rName})`;
  div('inspector-empty').classList.add('hidden');
  div('inspector-body').classList.remove('hidden');
  await fetchCellDetails(id);
  if (inp('chk-auto-neigh').checked) {
    await highlightNeighbours(id, 'both', 1, true);
  } else {
    updatePointHighlightsFromSelection();
  }
  updateLesionPreviewSphere();
}

async function fetchCellDetails(id: number): Promise<void> {
  try {
    const cd = await httpJSON<CellDetails>(`/api/cell/${id}`);
    if (store.selectedId === id) {
      store.cellDetails = cd;
      renderInspector();
    }
  } catch (e) {
    showToast(`Cell details failed: ${String((e as Error).message)}`);
  }
}

function updatePointHighlightsFromSelection(extraNodes?: number[], extraCode = HL_PATH): void {
  store.pointHighlights.clear();
  if (store.selectedId !== null) store.pointHighlights.set(store.selectedId, HL_SELECTED);
  if (store.pathTargetId !== null) store.pointHighlights.set(store.pathTargetId, HL_PATH);
  if (extraNodes) {
    for (const n of extraNodes) {
      if (n !== store.selectedId && n !== store.pathTargetId) store.pointHighlights.set(n, extraCode);
    }
  }
  store.dirtyPoints = true;
}

async function highlightNeighbours(id: number, mode: string, maxDepth: number, mergeWithSelection: boolean): Promise<void> {
  try {
    const p = await httpJSON<PathwayResult>('/api/pathways', 'POST', {
      source_id: id, mode, max_depth: maxDepth, max_nodes: 1500,
    });
    store.pathResult = p;
    if (mode === 'upstream') {
      store.hlGroups = [{ edges: p.edges, color: [0.25, 0.95, 0.55] }];
      const others = p.nodes.filter((n) => n !== id);
      updatePointHighlightsFromSelection(mergeWithSelection ? others : undefined, HL_UPSTREAM);
      for (const n of others) store.pointHighlights.set(n, HL_UPSTREAM);
    } else if (mode === 'downstream') {
      store.hlGroups = [{ edges: p.edges, color: [0.78, 0.42, 1.0] }];
      const others = p.nodes.filter((n) => n !== id);
      updatePointHighlightsFromSelection(mergeWithSelection ? others : undefined, HL_DOWNSTREAM);
      for (const n of others) store.pointHighlights.set(n, HL_DOWNSTREAM);
    } else {
      const ups = new Set(p.upstream_nodes || []);
      store.hlGroups = [{ edges: p.edges, color: [0.3, 0.85, 1.0] }];
      updatePointHighlightsFromSelection(mergeWithSelection ? p.nodes : undefined, HL_UPSTREAM);
      for (const n of p.nodes) {
        if (n === id) continue;
        if (!mergeWithSelection) store.pointHighlights.set(n, ups.has(n) ? HL_UPSTREAM : HL_DOWNSTREAM);
        else store.pointHighlights.set(n, ups.has(n) ? HL_UPSTREAM : HL_DOWNSTREAM);
      }
      if (mergeWithSelection) {
        store.pointHighlights.set(id, HL_SELECTED);
        if (store.pathTargetId !== null) store.pointHighlights.set(store.pathTargetId, HL_PATH);
      }
    }
    store.dirtyHighlights = true;
    store.dirtyPoints = true;
    renderPathInfo(p);
  } catch (e) {
    showToast(`Pathway query failed: ${String((e as Error).message)}`);
  }
}

async function highlightBetween(sourceId: number, targetId: number): Promise<void> {
  try {
    const metric = sel('sel-path-metric').value;
    const p = await httpJSON<PathwayResult>('/api/pathways', 'POST', {
      source_id: sourceId, target_id: targetId, mode: 'between', max_depth: 10, max_paths: 6, metric,
    });
    store.pathResult = p;
    store.hlGroups = [{ edges: p.edges, color: [1.0, 0.82, 0.12] }];
    updatePointHighlightsFromSelection(p.nodes, HL_PATH);
    store.pointHighlights.set(sourceId, HL_SELECTED);
    store.pointHighlights.set(targetId, HL_PATH);
    store.dirtyPoints = true;
    store.dirtyHighlights = true;
    renderPathInfo(p);
    if (p.paths && p.paths.length === 0) showToast(`No path found between #${sourceId} and #${targetId} within depth 10`, false, 3500);
  } catch (e) {
    showToast(`Between-path query failed: ${String((e as Error).message)}`);
  }
}

function renderPathInfo(p: PathwayResult): void {
  const pi = div('path-info');
  if (p.mode === 'between') {
    const np = p.paths ? p.paths.length : 0;
    pi.innerHTML = '';
    pi.textContent = `Paths #${p.source_id} → #${p.target_id} (${p.metric}): ${np} found, ${p.edges.length} unique edges${p.truncated ? ' (search truncated)' : ''}.`;
  } else {
    pi.textContent = `${p.mode.toUpperCase()} of #${p.source_id}: ${p.nodes.length} cells, ${p.edges.length} synapses${p.truncated ? ' (truncated at limits)' : ''}.`;
  }
  const pl = div('path-list');
  pl.innerHTML = '';
  if (p.mode === 'between' && p.paths) {
    p.paths.forEach((path, idx) => {
      const row = document.createElement('div');
      row.className = 'path-row';
      const seq = path.nodes.length > 10 ? `${path.nodes.slice(0, 5).join('→')}→…→${path.nodes.slice(-3).join('→')}` : path.nodes.join('→');
      row.textContent = `#${idx + 1} (${path.nodes.length - 1} hops, cost ${path.cost}): ${seq}`;
      row.style.cursor = 'pointer';
      row.title = 'Click to isolate this path highlight';
      row.addEventListener('click', () => {
        store.hlGroups = [{ edges: path.edges, color: [1.0, 0.85, 0.15] }];
        store.pointHighlights.clear();
        path.nodes.forEach((n) => store.pointHighlights.set(n, n === p.source_id ? HL_SELECTED : HL_PATH));
        store.dirtyPoints = true;
        store.dirtyHighlights = true;
      });
      pl.appendChild(row);
    });
  }
}

function clearHighlights(keepSelection: boolean): void {
  store.pathResult = null;
  store.pathTargetId = null;
  store.hlGroups = [];
  if (keepSelection && store.selectedId !== null) {
    store.pointHighlights = new Map([[store.selectedId, HL_SELECTED]]);
  } else {
    store.pointHighlights.clear();
  }
  store.dirtyHighlights = true;
  store.dirtyPoints = true;
  div('path-info').textContent = 'Select a cell and use Pathways buttons or Shift+Click a target cell.';
  div('path-list').innerHTML = '';
}

// ---------- rendering inspector & panels ----------
function renderInspector(): void {
  const cd = store.cellDetails;
  if (!cd || store.selectedId === null) return;
  const id = store.selectedId;
  const liveAct = id < store.nAlloc ? store.activation[id] : cd.activation;
  const liveAlpha = id < store.nAlloc ? store.alpha[id] : cd.alpha;
  const liveAlive = id < store.nAlloc ? store.alive[id] === 1 : cd.alive;

  $('ci-id').textContent = `Cell #${cd.id}`;
  const rg = $('ci-region');
  rg.textContent = cd.region;
  rg.style.background = rgbToHex(regionColor(cd.region_id));
  rg.style.color = '#08111e';
  const st = $('ci-state');
  st.textContent = cd.lesioned ? (cd.alive ? 'lesioned (silenced)' : 'ablated / dead') : liveAlive ? 'alive' : 'inactive';
  st.className = liveAlive && !cd.lesioned ? 'pill pill-ok' : 'pill pill-bad';

  $('ci-pos').textContent = cd.position.map((x) => x.toFixed(3)).join(', ');
  $('ci-alpha').textContent = fmt(liveAlpha, 4);
  $('ci-act').textContent = fmt(liveAct, 4);
  $('ci-age').textContent = `${cd.age} / ${Math.round(cd.last_active)}`;
  $('ci-res').textContent = fmt(cd.resources, 3);
  $('ci-geom-n').textContent = String(cd.geom_neighbor_count);
  $('ci-deg').textContent = `${cd.in_degree} / ${cd.out_degree}`;
  $('ci-elig').textContent = fmt(cd.mean_abs_incoming_eligibility, 5);
  const mcBox = $('mc-named-fields');
  const eligLabel = $('ci-elig').previousElementSibling;
  const subHidden = $('subhead-hidden');
  if (cd.engine_kind === 'microcircuit' && cd.microcircuit) {
    const m = cd.microcircuit;
    mcBox.textContent =
      `MC named (µm pos ${(cd.position_um || []).map((x) => x.toFixed(1)).join(',')}): ` +
      `v=${Number(m.v_mv).toFixed(2)}mV gA=${Number(m.g_ampa).toFixed(3)} gN=${Number(m.g_nmda).toFixed(3)} gG=${Number(m.g_gaba).toFixed(3)} ` +
      `rate~${Number(m.rate_recent_hz).toFixed(1)}Hz class=${String(m.cell_class_label)} PV=${Number(m.c_PV).toFixed(0)} SST=${Number(m.c_SST).toFixed(0)} 5HT3=${Number(m.c_5HT3aR).toFixed(0)} VIP=${Number(m.vip_expr).toFixed(2)}`;
    if (eligLabel) eligLabel.textContent = 'Mean |in conductance weight|';
    subHidden.textContent = 'Latent/hidden channels (omitted on microcircuit)';
  } else {
    mcBox.textContent = '';
    if (eligLabel) eligLabel.textContent = 'Mean |in eligibility|';
    subHidden.textContent = 'Hidden channels (selected state channels)';
  }

  drawHiddenBars(cv('chart-hidden'), cd.hidden);
  drawLineChart(cv('chart-trace'), [{ values: cd.activity_trace.activation, color: '#38bdf8', label: 'activation' }], { minY: -1, maxY: 1, hline: 0, hlineColor: '#1e293b' });

  const gList = div('ci-geom-list');
  gList.innerHTML = '';
  for (const gid of cd.geometric_neighbors) {
    const c = document.createElement('span');
    c.className = 'chip';
    c.textContent = String(gid);
    c.title = `Select geometric neighbour #${gid}`;
    c.addEventListener('click', () => void selectCell(gid));
    gList.appendChild(c);
  }

  const fillSyns = (el: HTMLElement, list: CellDetails['strongest_incoming'], isIn: boolean) => {
    el.innerHTML = '';
    if (!list.length) {
      el.innerHTML = '<div class="muted">none</div>';
      return;
    }
    for (const s of list) {
      const other = isIn ? s.source : s.target;
      const row = document.createElement('div');
      row.className = 'syn-row';
      const wCol = s.weight >= 0 ? '#2dd4bf' : '#fb7185';
      row.innerHTML = `<span style="color:${wCol}">${s.weight >= 0 ? '+' : ''}${s.weight.toFixed(4)}</span> ${isIn ? 'from' : 'to'} <b>#${other}</b> <span class="muted">age ${s.age}, ss ${s.structural_strength}</span>`;
      row.title = `Click to select cell #${other} (ss=${s.structural_strength}, elig=${s.eligibility})`;
      row.addEventListener('click', () => void selectCell(other));
      el.appendChild(row);
    }
  };
  fillSyns(div('ci-in-list'), cd.strongest_incoming, true);
  fillSyns(div('ci-out-list'), cd.strongest_outgoing, false);

  const evEl = div('ci-events');
  evEl.innerHTML = '';
  if (!cd.recent_synapse_events.length) evEl.innerHTML = '<div class="muted">No recent creation/pruning events for this cell yet.</div>';
  for (const e of cd.recent_synapse_events) {
    const row = document.createElement('div');
    row.className = 'ev-mini-row';
    row.textContent = `[${e.step}] ${e.type === 'synapse_creation' ? '+' : '−'} ${e.cause} (${e.ids.count ?? '?'})`;
    evEl.appendChild(row);
  }
}

function shortRegion(name: string): string {
  if (name.endsWith('_l')) return name.slice(0, 3) + 'L';
  if (name.endsWith('_r')) return name.slice(0, 3) + 'R';
  return name.slice(0, 4);
}

function renderRegionsPanel(): void {
  const m = store.metrics;
  if (!m) return;
  const names = store.regionNames;
  const colors = names.map((_, i) => rgbToHex(regionColor(i, names.length)));
  drawHBarChart(cv('chart-regions'), names, m.regional_activity || [], colors);

  $('st-comp').textContent = m.connected_components >= 0 ? String(m.connected_components) : '…';
  $('st-wlen').textContent = fmt(m.mean_wiring_length, 4);
  $('st-twlen').textContent = fmt(m.total_wiring_length, 2);
  $('st-indeg').textContent = `${fmt(m.in_degree_mean, 2)} / ${m.in_degree_max ?? '—'}`;
  $('st-outdeg').textContent = `${fmt(m.out_degree_mean, 2)} / ${m.out_degree_max ?? '—'}`;
  $('st-sync').textContent = fmt(m.synchrony, 4);
  $('st-rates').textContent = `${fmt(m.synapse_creation_rate_per_1k_steps, 1)} / ${fmt(m.synapse_pruning_rate_per_1k_steps, 1)}`;
  $('st-wabs').textContent = fmt(m.weight_abs_mean, 4);
  $('st-wdelta').textContent = `${fmt(m.weight_delta_mean, 5)} / ${fmt(m.weight_delta_abs_max, 5)}`;

  $('m-phase').textContent = m.phase;
  $('m-cells-b').textContent = `${m.alive_cells} / ${m.max_cells_budget}`;
  $('m-syn-b').textContent = `${fmtInt(m.synapse_count)} / ${fmtInt(m.max_synapses_budget)}`;
  $('h-ckpt').textContent = fmt(m.checkpoint_duration_ms, 2);
  $('h-spat').textContent = fmt(m.spatial_index_rebuild_ms, 3);
  $('h-tmem').textContent = fmt(m.tensor_state_mb, 2);
  $('h-warn').textContent = String(m.numerical_warnings ?? 0);
  $('h-gnorm').textContent = `${fmt(m.online_grad_norm, 5)} (${m.online_updates_total ?? 0} updates)`;
  const tim = m.step_timings_ms || {};
  $('h-timings').textContent = Object.entries(tim).map(([k, v]) => `${k.slice(0, 10)}:${Number(v).toFixed(2)}`).join(' ') || '…';

  drawRegionMatrix(m);
}

function drawRegionMatrix(m: Metrics): void {
  const canvas = cv('chart-matrix');
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(200, Math.floor(rect.width || 300));
  const r = store.regionNames.length;
  if (r === 0) return;
  const h = Math.min(300, Math.max(180, r * 22 + 50));
  canvas.setAttribute('height', String(h));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#090e18';
  ctx.fillRect(0, 0, w, h);

  const counts: number[] | undefined = m.synapses_by_region_pair;
  const padL = 44, padT = 38;
  const cellW = (w - padL - 6) / r;
  const cellH = Math.min(cellW, (h - padT - 8) / r);
  const offDiagCounts = (counts || []).map((v, idx) => (Math.floor(idx / r) === idx % r ? 0 : v));
  const maxC = Math.max(1, ...offDiagCounts);

  ctx.font = '8px ui-monospace, monospace';
  ctx.textAlign = 'center';
  for (let c = 0; c < r; c++) {
    ctx.save();
    ctx.fillStyle = '#9fb3cc';
    ctx.translate(padL + c * cellW + cellW / 2, padT - 4);
    ctx.rotate(-Math.PI / 3.2);
    ctx.fillText(shortRegion(store.regionNames[c]), 0, 0);
    ctx.restore();
  }
  ctx.textAlign = 'left';
  for (let rr = 0; rr < r; rr++) {
    ctx.fillStyle = '#9fb3cc';
    ctx.fillText(shortRegion(store.regionNames[rr]), 2, padT + rr * cellH + cellH / 2 + 3);
    for (let cc = 0; cc < r; cc++) {
      const idx = rr * r + cc;
      const val = counts ? counts[idx] : 0;
      const t = rr === cc ? 0 : Math.pow(val / maxC, 0.5);
      const col = rr === cc ? [0.08, 0.11, 0.16] as RGB : heatColor(t);
      ctx.fillStyle = `rgb(${Math.round(col[0] * 255)},${Math.round(col[1] * 255)},${Math.round(col[2] * 255)})`;
      ctx.fillRect(padL + cc * cellW + 1, padT + rr * cellH + 1, cellW - 2, cellH - 2);
      if (val > 0 && cellW > 22) {
        ctx.fillStyle = t > 0.55 ? '#08111e' : '#cbd5e1';
        ctx.font = '8px ui-monospace, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(String(val), padL + cc * cellW + cellW / 2, padT + rr * cellH + cellH / 2 + 3);
        ctx.textAlign = 'left';
      }
    }
  }
  // Store geometry for click handler
  (canvas as any)._matrixGeom = { padL, padT, cellW, cellH, r };
}

// ---------- lesion UI ----------
let lesionConfirmArmed = false;
let lesionConfirmTimer: number | null = null;

function updateLesionPreviewSphere(): void {
  const mode = sel('sel-lesion-mode').value;
  const center = [numIn('inp-les-cx', 0), numIn('inp-les-cy', 0.1), numIn('inp-les-cz', 0.15)];
  const radius = numIn('inp-les-radius', 0.25);
  const show = mode === 'sphere' && inp('chk-lesion-preview').checked;
  scene.setLesionPreview(true, center, radius, show);
}

function buildLesionSpec(): Record<string, any> {
  const target = sel('sel-lesion-target').value;
  const mode = sel('sel-lesion-mode').value;
  const spec: Record<string, any> = {
    target,
    mode,
    kind: sel('sel-lesion-kind').value,
    fraction: Math.min(1, Math.max(0.01, numIn('inp-les-frac', 1))),
  };
  if (mode === 'sphere') {
    spec.center = [numIn('inp-les-cx', 0), numIn('inp-les-cy', 0.1), numIn('inp-les-cz', 0.15)];
    spec.radius = numIn('inp-les-radius', 0.25);
  } else if (mode === 'region') {
    spec.region = Number(sel('sel-les-region').value);
  } else if (mode === 'between') {
    spec.src_region = Number(sel('sel-les-srcreg').value);
    spec.dst_region = Number(sel('sel-les-dstreg').value);
  }
  return spec;
}

async function onApplyLesion(): Promise<void> {
  const b = btn('btn-apply-lesion');
  if (!lesionConfirmArmed) {
    lesionConfirmArmed = true;
    b.textContent = 'Click again to confirm LESION';
    lesionConfirmTimer = window.setTimeout(() => {
      lesionConfirmArmed = false;
      b.textContent = 'Apply lesion';
    }, 3500);
    return;
  }
  if (lesionConfirmTimer !== null) window.clearTimeout(lesionConfirmTimer);
  lesionConfirmArmed = false;
  b.textContent = 'Apply lesion';
  const spec = buildLesionSpec();
  sendCommand({ type: 'apply_lesion', ...spec }, (res) => {
    if (res.ok) {
      const les = res.result?.lesion || {};
      showToast(`Lesion applied: lost ${les.lost_cells ?? 0} cells, ${les.lost_synapses ?? 0} synapses`, true, 4000);
      window.setTimeout(() => void refreshBundles(), 150);
    } else {
      showToast(`Lesion rejected: ${res.error}`, false, 6000);
    }
  });
}

function renderLesionCases(): void {
  const m = store.metrics;
  const wrap = div('lesion-cases');
  if (!m || !m.lesions || m.lesions.length === 0) {
    wrap.innerHTML = '<div class="muted">No lesions applied in this lifetime yet.</div>';
    return;
  }
  wrap.innerHTML = '';
  for (const c of [...m.lesions].reverse()) {
    const card = document.createElement('div');
    card.className = 'lesion-card';
    const frt = c.functional_recovery_time_steps !== null ? `${c.functional_recovery_time_steps} steps` : 'not yet';
    const regFrac = c.synaptic_regrowth_fraction_of_lost !== undefined && c.synaptic_regrowth_fraction_of_lost !== null
      ? `${(c.synaptic_regrowth_fraction_of_lost * 100).toFixed(1)}%`
      : '—';
    card.innerHTML = `
      <div><b>Lesion #${c.id}</b> @ step ${c.applied_step} <span class="pill ${c.currently_recovered ? 'pill-ok' : 'pill-warn'}">${c.currently_recovered ? 'recovered' : 'tracking'}</span></div>
      <div class="muted">Lost cells ${c.lesion_size.lost_cells}, silenced ${c.lesion_size.silenced_cells}, lost syn ${c.lesion_size.lost_synapses}</div>
      <div>Acc pre ${(c.pre_task_accuracy * 100).toFixed(1)}% → post ${(c.initial_post_task_accuracy * 100).toFixed(1)}% → now ${(c.current_task_accuracy * 100).toFixed(1)}% (chance check below)</div>
      <div>Immediate deficit: <b>${(c.immediate_functional_deficit * 100).toFixed(1)}</b> pts · now: ${(c.current_functional_deficit * 100).toFixed(1)} pts</div>
      <div>Anatomical cell regrowth: <b>${c.anatomical.anatomical_cell_regrowth}</b> · net syn change: ${c.anatomical.net_synapses_added_since_lesion} · gross created: ${c.anatomical.gross_synapses_created_since_lesion ?? '—'}</div>
      <div>Exact lost edge reformation: <b>${regFrac}</b> · Jaccard pre: ${fmt(c.jaccard_with_pre_lesion, 3)}</div>
      <div>Functional recovery time: <b>${frt}</b> · act ratio ${fmt(c.activity_recovery_ratio, 2)}</div>
    `;
    wrap.appendChild(card);
  }
}

// ---------- timeline ----------
function buildTimelineFilters(): void {
  const tf = div('timeline-filters');
  for (const t of ALL_EVENT_TYPES) {
    const chip = document.createElement('span');
    chip.className = 'fchip on';
    chip.textContent = t.replace('synapse_', 'syn.').replace('_', ' ');
    chip.style.borderColor = EVENT_COLORS[t] || '#1e2d44';
    chip.addEventListener('click', () => {
      if (store.enabledEventTypes.has(t)) store.enabledEventTypes.delete(t);
      else store.enabledEventTypes.add(t);
      chip.classList.toggle('on', store.enabledEventTypes.has(t));
      renderTimeline();
    });
    tf.appendChild(chip);
  }
}

function cellIdFromEvent(e: EventItem): number | null {
  const ids = e.ids || {};
  for (const k of ['cell', 'cell_id', 'source', 'src']) {
    if (typeof ids[k] === 'number') return ids[k];
  }
  if (Array.isArray(ids.cells) && ids.cells.length > 0 && typeof ids.cells[0] === 'number') return ids.cells[0];
  if (Array.isArray(ids.edges) && ids.edges.length > 0 && Array.isArray(ids.edges[0])) {
    const pair = ids.edges[0];
    if (typeof pair[0] === 'number' && pair[0] < store.nAlloc) return pair[0];
  }
  return null;
}

function renderTimeline(): void {
  const search = inp('inp-event-search').value.trim().toLowerCase();
  const matches: EventItem[] = [];
  for (let i = store.eventsList.length - 1; i >= 0 && matches.length < 400; i--) {
    const e = store.eventsList[i];
    if (e.seq <= store.clearedBeforeSeq) continue;
    if (!store.enabledEventTypes.has(e.type)) continue;
    if (search) {
      const hay = `${e.cause} ${e.type} ${JSON.stringify(e.ids)} ${JSON.stringify(e.values)}`.toLowerCase();
      if (!hay.includes(search)) continue;
    }
    matches.push(e);
  }
  matches.reverse(); // chronological
  const tbody = $('ev-tbody');
  tbody.innerHTML = '';
  const frag = document.createDocumentFragment();
  for (const e of matches) {
    const tr = document.createElement('tr');
    const tdS = document.createElement('td');
    tdS.textContent = String(e.step);
    const tdT = document.createElement('td');
    tdT.className = 'ev-type';
    tdT.style.color = EVENT_COLORS[e.type] || '#cbd5e1';
    tdT.textContent = e.type;
    const tdC = document.createElement('td');
    tdC.textContent = e.cause;
    const tdV = document.createElement('td');
    const idStr = JSON.stringify(e.ids);
    const valStr = JSON.stringify(e.values);
    let combined = `${idStr.length > 90 ? idStr.slice(0, 90) + '…' : idStr}  ${valStr}`;
    if (combined.length > 240) combined = combined.slice(0, 240) + '…';
    tdV.textContent = combined;
    tr.appendChild(tdS); tr.appendChild(tdT); tr.appendChild(tdC); tr.appendChild(tdV);
    tr.title = `${JSON.stringify(e.ids, null, 1)}\n${JSON.stringify(e.values, null, 1)}`;
    tr.addEventListener('click', () => {
      const cid = cellIdFromEvent(e);
      if (cid !== null) void selectCell(cid);
    });
    frag.appendChild(tr);
  }
  tbody.appendChild(frag);
  $('lbl-ev-count').textContent = `${matches.length} shown · ${store.eventsList.length} buffered · last seq ${store.lastSeq}`;
  if (inp('chk-autoscroll').checked) {
    const body = div('timeline-body');
    body.scrollTop = body.scrollHeight;
  }
}

// ---------- metrics header & charts ----------
function updateHeaderAndMetricsUI(): void {
  const m = store.metrics;
  if (!m) return;
  $('lbl-step').textContent = fmtInt(store.step);
  $('kpi-sps').textContent = fmt(m.sim_steps_per_second, 0);
  $('kpi-fps').textContent = fmt(currentFps, 1);
  $('kpi-alive').textContent = fmtInt(m.alive_cells);
  $('kpi-syn').textContent = fmtInt(m.synapse_count);
  $('kpi-eq').textContent = fmtInt(m.event_queue_size);
  $('kpi-mem').textContent = fmt(m.memory_rss_mb, 0);

  $('lbl-acc').textContent = m.task_samples > 0 ? `${(m.task_accuracy_rolling * 100).toFixed(1)}%` : '—';
  $('lbl-chance').textContent = `${(m.chance_level * 100).toFixed(0)}%`;
  $('lbl-loss').textContent = fmt(m.task_loss_rolling, 4);
  const td = m.task_details || {};
  const epIdx = td.episode_index;
  $('lbl-episodes').textContent = epIdx !== undefined ? String(epIdx) : (m.lifetime_step > 0 ? '…' : '0');
  $('lbl-cpc').textContent = m.compute_per_correct_response_steps !== null && m.compute_per_correct_response_steps !== undefined
    ? `${fmt(m.compute_per_correct_response_steps, 1)} steps/correct` : 'compute/correct —';
  if (typeof m.curriculum_phase === 'string' && m.curriculum_phase.length > 0) {
    const oDiff = Number(m.readout_o_ro_diff_hz_online ?? 0);
    $('lbl-learning-stats').textContent = `Arm A local rule (frozen f_theta) · ${m.curriculum_phase}${m.task_phase ? ' · ' + m.task_phase : ''} · O diff ${fmt(oDiff, 2)} Hz`;
  } else {
    $('lbl-learning-stats').textContent = `RLS readout + three-factor internal · grad norm ${fmt(m.online_grad_norm, 4)} · updates ${m.online_updates_total ?? 0}`;
  }

  drawLineChart(cv('chart-task'), [{ values: store.history.map((h) => h.acc), color: '#fb923c', label: 'acc (rolling)' }], {
    minY: 0, maxY: 1, hline: m.chance_level ?? 0.5, hlineColor: '#94a3b8',
  });

  if (store.selectedId !== null && store.cellDetails) {
    // Update lightweight live fields even between full cell detail refreshes
    $('ci-act').textContent = fmt(store.activation[store.selectedId], 4);
    $('ci-alpha').textContent = fmt(store.alpha[store.selectedId], 4);
  }
  renderLesionCases();
}

function updateSnapshotDropdown(): void {
  const s = sel('sel-snap-list');
  const old = s.value;
  s.innerHTML = '';
  const def = document.createElement('option');
  def.value = '';
  def.textContent = store.savedSnapshots.length ? 'Saved snapshots…' : 'No saved snapshots yet';
  s.appendChild(def);
  for (const name of store.savedSnapshots) {
    const o = document.createElement('option');
    o.value = name;
    o.textContent = name;
    s.appendChild(o);
  }
  if (store.savedSnapshots.includes(old)) s.value = old;
}

function formatEvalResult(r: any): string {
  const lines: string[] = [];
  lines.push(`Task: ${r.task}   frozen plasticity: ${r.plasticity_enabled}`);
  lines.push(`Accuracy: ${(r.accuracy * 100).toFixed(2)}%  (chance ${(r.chance_level * 100).toFixed(1)}%, above chance +${(r.above_chance * 100).toFixed(2)} pts)`);
  lines.push(`Mean loss: ${fmt(r.loss, 4)}  · eval steps: ${r.eval_steps} (warmup skipped ${r.warmup_steps_skipped})`);
  if (r.canonical_lifetime_step_before !== undefined) {
    lines.push(`Canonical step before/after: ${r.canonical_lifetime_step_before} / ${r.canonical_lifetime_step_after} (unchanged = ${r.canonical_lifetime_step_before === r.canonical_lifetime_step_after})`);
  }
  if (r.retention_old_mean_accuracy !== undefined) {
    lines.push(`Retention old mappings mean acc: ${(r.retention_old_mean_accuracy * 100).toFixed(2)}% · current mapping probe: ${(r.current_mapping_probe_accuracy * 100).toFixed(2)}%`);
  }
  if (r.probe_by_mapping) {
    for (const [k, v] of Object.entries(r.probe_by_mapping)) {
      const item = v as any;
      lines.push(`  mapping ${k}: acc ${(item.accuracy * 100).toFixed(1)}%`);
    }
  }
  return lines.join('\n');
}

async function runEvaluation(snapshotName?: string, probeMappings = false): Promise<void> {
  div('eval-result').textContent = 'Running evaluation on a frozen clone (canonical lifetime untouched)…';
  div('eval-result').classList.remove('muted');
  try {
    const r = await httpJSON('/api/evaluate', 'POST', {
      snapshot_name: snapshotName || undefined,
      steps: 800,
      probe_mappings: probeMappings,
    });
    div('eval-result').textContent = formatEvalResult(r);
  } catch (e) {
    div('eval-result').textContent = `Evaluation failed: ${String((e as Error).message)}`;
  }
}

// ---------- wiring UI events ----------
function wireUI(): void {
  btn('btn-play').addEventListener('click', () => {
    sendCommand({ type: store.running ? 'pause' : 'start' });
  });
  sel('sel-speed').addEventListener('change', () => {
    sendCommand({ type: 'set_speed', speed: Number(sel('sel-speed').value) });
  });

  sel('sel-color-mode').addEventListener('change', () => { store.dirtyPoints = true; });
  inp('rng-pt-size').addEventListener('input', () => {
    $('lbl-pt-size').textContent = Number(inp('rng-pt-size').value).toFixed(1);
    store.dirtyPoints = true;
  });
  inp('chk-show-syn').addEventListener('change', () => {
    scene.setShowSynapses(inp('chk-show-syn').checked);
  });
  sel('sel-syn-color').addEventListener('change', () => { store.dirtyLines = true; });
  inp('chk-show-geom').addEventListener('change', () => { void refreshGeomEdges(); });
  inp('chk-show-bundles').addEventListener('change', () => { store.dirtyBundles = true; });
  inp('chk-show-labels').addEventListener('change', () => { store.dirtyBundles = true; });
  inp('chk-lesion-preview').addEventListener('change', () => updateLesionPreviewSphere());
  inp('chk-auto-neigh').addEventListener('change', () => {
    if (!inp('chk-auto-neigh').checked) clearHighlights(true);
  });

  for (const id of ['rng-max-edges', 'inp-min-w', 'inp-min-act', 'inp-min-deg']) {
    $(id).addEventListener('change', () => {
      if (id === 'rng-max-edges') $('lbl-max-edges').textContent = String(intIn('rng-max-edges', 20000));
      onViewFilterChanged();
    });
  }
  inp('rng-max-edges').addEventListener('input', () => {
    $('lbl-max-edges').textContent = String(intIn('rng-max-edges', 20000));
  });
  sel('sel-src-region').addEventListener('change', () => onViewFilterChanged());
  sel('sel-dst-region').addEventListener('change', () => onViewFilterChanged());
  btn('btn-all-regions').addEventListener('click', () => {
    store.visibleRegions = new Set(store.regionNames.map((_, i) => i));
    syncRegionChipClasses();
    onViewFilterChanged();
  });
  btn('btn-clear-reg-filter').addEventListener('click', () => {
    sel('sel-src-region').value = '-1';
    sel('sel-dst-region').value = '-1';
    onViewFilterChanged();
  });

  const updateClip = () => {
    const enabled = inp('chk-clip').checked;
    const axis = sel('sel-clip-axis').value as 'x' | 'y' | 'z';
    const dir = Number(sel('sel-clip-dir').value);
    const off = Number(inp('rng-clip-val').value);
    $('lbl-clip-val').textContent = off.toFixed(2);
    scene.setClip(enabled, axis, dir, off);
  };
  inp('chk-clip').addEventListener('change', updateClip);
  sel('sel-clip-axis').addEventListener('change', updateClip);
  sel('sel-clip-dir').addEventListener('change', updateClip);
  inp('rng-clip-val').addEventListener('input', updateClip);

  // Pathways buttons
  const reqPath = (mode: string) => {
    if (store.selectedId === null) { showToast('Select a cell first'); return; }
    void highlightNeighbours(store.selectedId, mode, 3, false);
  };
  btn('btn-path-up').addEventListener('click', () => reqPath('upstream'));
  btn('btn-path-down').addEventListener('click', () => reqPath('downstream'));
  btn('btn-path-both').addEventListener('click', () => reqPath('both'));
  btn('btn-path-clear').addEventListener('click', () => clearHighlights(true));
  sel('sel-path-metric').addEventListener('change', () => {
    if (store.selectedId !== null && store.pathTargetId !== null) void highlightBetween(store.selectedId, store.pathTargetId);
  });

  // Plasticity & learning toggles
  inp('chk-plasticity').addEventListener('change', () => {
    const en = inp('chk-plasticity').checked;
    sendCommand({ type: 'set_plasticity', enabled: en }, (r) => { if (!r.ok) inp('chk-plasticity').checked = !en; });
  });
  inp('chk-structural').addEventListener('change', () => {
    const en = inp('chk-structural').checked;
    sendCommand({ type: 'set_structural_plasticity', enabled: en }, (r) => { if (!r.ok) inp('chk-structural').checked = !en; });
  });
  inp('chk-online-learn').addEventListener('change', () => {
    const en = inp('chk-online-learn').checked;
    sendCommand({ type: 'set_online_learning', enabled: en }, (r) => { if (!r.ok) inp('chk-online-learn').checked = !en; });
  });

  // Stimulation
  btn('btn-stimulate').addEventListener('click', () => {
    const tMode = sel('sel-stim-target').value;
    const base: Record<string, any> = {
      type: 'stimulate',
      value: numIn('inp-stim-val', 3.0),
      duration: Math.max(1, intIn('inp-stim-dur', 20)),
      kind: sel('sel-stim-kind').value,
    };
    if (tMode === 'selected') {
      if (store.selectedId === null) { showToast('Select a cell first (or choose region target)'); return; }
      base.cell_ids = [store.selectedId];
    } else if (tMode === 'region') {
      base.region = Number(sel('sel-stim-region').value);
      base.fraction = 0.25;
    } else {
      if (store.selectedId !== null) {
        const p = store.positions;
        base.center = [p[3 * store.selectedId], p[3 * store.selectedId + 1], p[3 * store.selectedId + 2]];
      } else {
        base.center = [numIn('inp-les-cx', 0), numIn('inp-les-cy', 0.1), numIn('inp-les-cz', 0.15)];
      }
      base.radius = numIn('inp-stim-radius', 0.2);
    }
    sendCommand(base, (res) => {
      if (res.ok) showToast(`Stimulated ${res.result.target_count} cells`, true, 2000);
      else showToast(`Stimulate failed: ${res.error}`);
    });
  });

  // Task selection
  inp('inp-task-period').value = String(8);
  btn('btn-apply-task').addEventListener('click', () => {
    const name = sel('sel-task').value;
    const params = {
      period: Math.max(1, intIn('inp-task-period', 8)),
      delay: Math.max(0, intIn('inp-task-delay', 1)),
      episode_steps: Math.max(10, intIn('inp-task-ep', 400)),
    };
    sendCommand({ type: 'select_task', name, params }, (res) => {
      if (res.ok) showToast(`Selected task ${name} (brain state preserved)`, true, 3000);
      else showToast(`Task select failed: ${res.error}`);
    });
  });

  // Snapshots & evaluation
  btn('btn-create-snap').addEventListener('click', () => {
    const name = inp('inp-snap-name').value.trim();
    sendCommand({ type: 'create_snapshot', name: name || undefined }, (res) => {
      if (res.ok) {
        const sname = res.result.snapshot_name as string;
        if (!store.savedSnapshots.includes(sname)) store.savedSnapshots.push(sname);
        store.savedSnapshots.sort();
        updateSnapshotDropdown();
        sel('sel-snap-list').value = sname;
        showToast(`Snapshot "${sname}" created at step ${res.result.lifetime_step}`, true);
      } else showToast(`Snapshot failed: ${res.error}`);
    });
  });
  btn('btn-eval-current').addEventListener('click', () => void runEvaluation(undefined, false));
  btn('btn-eval-snap').addEventListener('click', () => {
    const name = sel('sel-snap-list').value;
    if (!name) { showToast('Choose a saved snapshot or click Eval current'); return; }
    void runEvaluation(name, false);
  });
  btn('btn-eval-retention').addEventListener('click', () => {
    const name = sel('sel-snap-list').value || undefined;
    void runEvaluation(name, true);
  });

  // Lesions
  for (const id of ['inp-les-cx', 'inp-les-cy', 'inp-les-cz', 'inp-les-radius']) {
    inp(id).addEventListener('input', () => {
      inp(id).dataset.userEdited = '1';
      updateLesionPreviewSphere();
    });
  }
  sel('sel-lesion-mode').addEventListener('change', updateLesionPreviewSphere);
  btn('btn-les-use-selected').addEventListener('click', () => {
    if (store.selectedId === null) { showToast('Select a cell first'); return; }
    const p = store.positions, i = store.selectedId;
    inp('inp-les-cx').value = p[3 * i].toFixed(4);
    inp('inp-les-cy').value = p[3 * i + 1].toFixed(4);
    inp('inp-les-cz').value = p[3 * i + 2].toFixed(4);
    inp('inp-les-cx').dataset.userEdited = '1';
    updateLesionPreviewSphere();
  });
  btn('btn-apply-lesion').addEventListener('click', () => void onApplyLesion());

  // Checkpoints
  btn('btn-save-ckpt').addEventListener('click', async () => {
    try {
      const r = await httpJSON('/api/checkpoint', 'POST', { name: `ui_step_${store.step}` });
      inp('inp-ckpt-path').value = r.path;
      showToast(`Checkpoint saved: ${r.path} (step ${r.lifetime_step})`, true, 5000);
    } catch (e) {
      showToast(`Checkpoint save failed: ${String((e as Error).message)}`);
    }
  });
  btn('btn-load-ckpt-path').addEventListener('click', () => {
    const p = inp('inp-ckpt-path').value.trim();
    if (!p) { showToast('Enter a checkpoint .pt path or use snapshot resume'); return; }
    sendCommand({ type: 'resume_checkpoint', path: p }, (res) => {
      if (res.ok) showToast(`Resumed lifetime at step ${res.result.lifetime_step}`, true, 4000);
      else showToast(`Resume failed: ${res.error}`, false, 6000);
    });
  });

  // Tabs
  document.querySelectorAll('.tab').forEach((tEl) => {
    tEl.addEventListener('click', () => {
      const tab = (tEl as HTMLElement).dataset.tab;
      document.querySelectorAll('.tab').forEach((el) => el.classList.toggle('active', (el as HTMLElement).dataset.tab === tab));
      div('tab-inspector').classList.toggle('hidden', tab !== 'inspector');
      div('tab-regions').classList.toggle('hidden', tab !== 'regions');
      if (tab === 'regions') renderRegionsPanel();
    });
  });

  // Region matrix click filter
  cv('chart-matrix').addEventListener('click', (ev) => {
    const canvas = cv('chart-matrix');
    const g = (canvas as any)._matrixGeom;
    if (!g) return;
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left, y = ev.clientY - rect.top;
    const cc = Math.floor((x - g.padL) / g.cellW);
    const rr = Math.floor((y - g.padT) / g.cellH);
    if (rr >= 0 && rr < g.r && cc >= 0 && cc < g.r) {
      sel('sel-src-region').value = String(rr);
      sel('sel-dst-region').value = String(cc);
      onViewFilterChanged();
      showToast(`Region filter: ${store.regionNames[rr]} → ${store.regionNames[cc]} (left panel filters)`, true, 3000);
    }
  });

  // Timeline
  buildTimelineFilters();
  inp('inp-event-search').addEventListener('input', () => renderTimeline());
  btn('btn-clear-events').addEventListener('click', () => {
    store.clearedBeforeSeq = store.lastSeq;
    renderTimeline();
  });
  btn('btn-timeline-toggle').addEventListener('click', () => {
    div('timeline-panel').classList.toggle('collapsed');
  });

  // Viewport overlays
  btn('btn-focus-sel').addEventListener('click', () => {
    if (store.selectedId !== null) {
      const p = store.positions, i = store.selectedId;
      scene.focusOn([p[3 * i], p[3 * i + 1], p[3 * i + 2]]);
    }
  });
  btn('btn-reset-cam').addEventListener('click', () => scene.resetCamera());

  // Pointer picking (distinguish click from orbit drag)
  const dom = scene.renderer.domElement;
  let downX = 0, downY = 0;
  dom.addEventListener('pointerdown', (ev) => {
    downX = ev.clientX;
    downY = ev.clientY;
  });
  dom.addEventListener('pointerup', (ev) => {
    if (Math.hypot(ev.clientX - downX, ev.clientY - downY) > 5) return;
    const hit = scene.pick(ev.clientX, ev.clientY);
    if (ev.shiftKey && hit !== null && store.selectedId !== null) {
      store.pathTargetId = hit;
      void highlightBetween(store.selectedId, hit);
    } else if (hit !== null) {
      store.pathTargetId = null;
      void selectCell(hit);
    } else if (!ev.shiftKey) {
      // click empty space: clear pathway overlay, keep selection inspector
      if (store.hlGroups.length > 0) clearHighlights(true);
    }
  });
}

// ---------- main loop ----------
let fpsFrames = 0;
let fpsWindowStart = performance.now();
let lastUiT = 0;
let lastChartT = 0;
let lastCellRefreshT = 0;
let lastHealthT = 0;
let lastTimelineRenderT = 0;

function frameLoop(now: number): void {
  try {
    scene.render();
    fpsFrames++;
    if (now - fpsWindowStart >= 1000) {
      currentFps = (fpsFrames * 1000) / (now - fpsWindowStart);
      fpsFrames = 0;
      fpsWindowStart = now;
    }

    if (now - lastUiT >= 70) {
      lastUiT = now;
      if (store.dirtyPoints) {
        const cm = sel('sel-color-mode').value;
        scene.setPoints({
          nAlloc: store.nAlloc,
          positions: store.positions,
          regionId: store.regionId,
          alive: store.alive,
          alpha: store.alpha,
          activation: store.activation,
          cellClass: store.cellClass,
          colorMode: cm,
          pointSizeBase: numIn('rng-pt-size', 2.4),
          visibleRegions: store.visibleRegions,
          highlights: store.pointHighlights,
        });
        store.dirtyPoints = false;
      }
      if (store.dirtyLines) {
        scene.setSynapses(
          store.synapses, store.positions, store.nAlloc,
          store.visibleRegions, store.regionId,
          sel('sel-syn-color').value, store.step,
        );
        scene.setShowSynapses(inp('chk-show-syn').checked);
        store.dirtyLines = false;
      }
      if (store.dirtyGhosts) {
        scene.setGhosts(store.ghosts, store.positions, store.nAlloc, store.step, store.visibleRegions, store.regionId);
        store.dirtyGhosts = false;
      }
      if (store.dirtyHighlights) {
        scene.setHighlightEdges(store.hlGroups, store.positions, store.nAlloc);
        store.dirtyHighlights = false;
      }
      if (store.dirtyBundles) {
        scene.setBundles(store.bundles, inp('chk-show-bundles').checked, store.visibleRegions);
        scene.setRegionLabels(store.regionNames, store.regionCentroids, inp('chk-show-labels').checked);
        store.dirtyBundles = false;
      }
      if (store.dirtyUI) {
        updateHeaderAndMetricsUI();
        store.dirtyUI = false;
      }
      updateLesionPreviewSphere();
      $('lbl-viewport-info').textContent = `${store.regionNames.length} regions · geom v${store.geometryVersion} · syn rev ${store.synRev}`;
    }

    if (now - lastTimelineRenderT >= 600) {
      lastTimelineRenderT = now;
      renderTimeline();
    }

    if (now - lastChartT >= 1000) {
      lastChartT = now;
      if (!div('tab-regions').classList.contains('hidden')) renderRegionsPanel();
      else if (!div('tab-inspector').classList.contains('hidden')) renderRegionsPanelMatrixOnly();
    }

    if (now - lastCellRefreshT >= 1400 && store.selectedId !== null) {
      lastCellRefreshT = now;
      void fetchCellDetails(store.selectedId);
    }

    if (now - lastHealthT >= 2000) {
      lastHealthT = now;
      if (wsConnected && ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'command', command: { type: 'report_viewer_metrics', fps: Math.round(currentFps * 10) / 10 } }));
        // periodic refresh of bundles for aggregate view / region labels
        void refreshBundles();
      }
    }
  } catch (err) {
    console.error("NCAlive viewer frame error", err);
  } finally {
    requestAnimationFrame(frameLoop);
  }
}

function renderRegionsPanelMatrixOnly(): void {
  if (store.metrics) drawRegionMatrix(store.metrics);
}

async function bootstrap(): Promise<void> {
  wireUI();
  connectWs();
  try {
    const st = await httpJSON<any>('/api/status');
    if (st && st.metrics && store.nAlloc === 0) {
      store.metrics = st.metrics;
      updateHeaderAndMetricsUI();
    }
  } catch {
    // WS snapshot will provide state
  }
  // Ensure a full snapshot shortly after connect
  window.setTimeout(() => {
    if (store.nAlloc === 0) void resyncSnapshot();
  }, 1500);
  requestAnimationFrame(frameLoop);
}

(window as any).ncaliveBrain = { store, scene, selectCell: (id: number) => selectCell(id) };
void bootstrap();
