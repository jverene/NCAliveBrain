export interface SynapsePayload {
  edges: number[][]; // [src, dst, weight, birth_step]
  matched_edges: number;
  total_synapses: number;
  sampled: boolean;
  synapses_revision: number;
  step: number;
}

export interface EventItem {
  seq: number;
  step: number;
  type: string;
  cause: string;
  ids: Record<string, any>;
  values: Record<string, any>;
}

export interface RegionBundles {
  region_names: string[];
  centroids: number[][];
  counts: number[];
  abs_weight_sum: number[];
  synapses_revision: number;
}

export interface LesionCase {
  id: number;
  applied_step: number;
  steps_since_lesion: number;
  lesion_size: {
    lost_cells: number;
    silenced_cells: number;
    lost_synapses: number;
    radius?: number | null;
    region?: any;
    center?: number[] | null;
  };
  pre_task_accuracy: number;
  initial_post_task_accuracy: number;
  immediate_functional_deficit: number;
  current_task_accuracy: number;
  current_functional_deficit: number;
  task_loss_current: number;
  pre_mean_abs_activation: number;
  current_mean_abs_activation: number;
  activity_compensation_delta: number;
  activity_recovery_ratio?: number | null;
  anatomical: {
    alive_cells_now: number;
    anatomical_cell_regrowth: number;
    synapses_now: number;
    synapses_immediately_after_lesion: number;
    net_synapses_added_since_lesion: number;
    gross_synapses_created_since_lesion: number;
    exact_lost_edge_reformation_fraction?: number | null;
  };
  functional_recovery_time_steps: number | null;
  currently_recovered: boolean;
  recovery_threshold: number;
  jaccard_with_pre_lesion?: number;
  original_lost_edges_reformed?: number;
  synaptic_regrowth_fraction_of_lost?: number | null;
  still_missing_lesion_edges?: number;
  [key: string]: any;
}

export interface Metrics {
  lifetime_step: number;
  phase: string;
  running: boolean;
  alive_cells: number;
  active_cells: number;
  mean_activation: number;
  mean_abs_activation: number;
  frac_active: number;
  regional_activity: number[];
  regional_activity_abs: number[];
  synchrony: number;
  alpha_mean: number;
  hidden_l2: number;
  nonfinite_values: number;
  synapse_count: number;
  task_loss_rolling: number;
  task_accuracy_rolling: number;
  chance_level: number;
  task_samples: number;
  connected_components: number;
  total_wiring_length: number;
  mean_wiring_length: number;
  in_degree_mean: number;
  in_degree_max: number;
  out_degree_mean: number;
  out_degree_max: number;
  weight_abs_mean: number;
  weight_delta_mean: number;
  weight_delta_abs_max: number;
  synapse_creation_rate_per_1k_steps: number;
  synapse_pruning_rate_per_1k_steps: number;
  synapses_created_total: number;
  synapses_pruned_total: number;
  cells_by_region: number[];
  sim_steps_per_second: number;
  viewer_fps: number;
  event_queue_size: number;
  memory_rss_mb: number;
  tensor_state_mb: number;
  spatial_index_rebuild_ms: number;
  checkpoint_duration_ms: number;
  numerical_warnings: number;
  plasticity_enabled: boolean;
  structural_enabled: boolean;
  online_learning_enabled: boolean;
  speed_steps_per_sec: number;
  max_cells_budget: number;
  max_synapses_budget: number;
  online_grad_norm: number;
  online_updates_total: number;
  compute_per_correct_response_steps: number | null;
  step_timings_ms: Record<string, number>;
  task_details: Record<string, any>;
  lesions: LesionCase[];
  dev_ticks: number;
  [key: string]: any;
}

export interface MetricsHistoryPoint {
  step: number;
  loss: number;
  acc: number;
  abs_act: number;
  synapses: number;
  created: number;
  pruned: number;
  alive: number;
}

export interface SnapshotMsg {
  type: 'snapshot';
  engine_kind?: string;
  cell_class?: number[];
  cell_class_legend?: Record<string, string>;
  step: number;
  phase: string;
  running: boolean;
  speed: number;
  plasticity_enabled: boolean;
  structural_enabled: boolean;
  online_learning_enabled: boolean;
  geometry_version: number;
  state_epoch: number;
  synapses_revision: number;
  n_allocated: number;
  region_names: string[];
  region_centroids?: number[][];
  positions: number[][];
  region_id: number[];
  alive: number[];
  alpha: number[];
  activation: number[];
  metrics: Metrics;
  metrics_history: MetricsHistoryPoint[];
  events: EventItem[];
  events_truncated: boolean;
  latest_event_seq: number;
  saved_snapshots: string[];
  synapses?: SynapsePayload;
  config_summary: Record<string, any>;
}

export interface DeltaMsg {
  type: 'delta';
  engine_kind?: string;
  step: number;
  phase: string;
  running: boolean;
  speed: number;
  plasticity_enabled: boolean;
  structural_enabled: boolean;
  online_learning_enabled: boolean;
  geometry_version: number;
  state_epoch: number;
  synapses_revision: number;
  metrics: Metrics;
  metrics_point: MetricsHistoryPoint | null;
  events: EventItem[];
  events_truncated: boolean;
  latest_event_seq: number;
  created_edges: number[][];
  pruned_edges: number[][];
  created_truncated: boolean;
  pruned_truncated: boolean;
  activation?: number[];
  alpha?: number[];
}

export interface SynInfo {
  source: number;
  target: number;
  weight: number;
  age: number;
  structural_strength: number;
  eligibility: number;
}

export interface CellDetails {
  id: number;
  region: string;
  region_id: number;
  position: number[];
  alive: boolean;
  lesioned: boolean;
  alpha: number;
  activation: number;
  hidden: number[];
  cell_type: number;
  age: number;
  last_active: number;
  birth_step: number;
  resources: number;
  development_signal: number[];
  geom_neighbor_count: number;
  geometric_neighbors: number[];
  geometric_neighbor_distances: number[];
  in_degree: number;
  out_degree: number;
  mean_abs_incoming_eligibility: number;
  strongest_incoming: SynInfo[];
  strongest_outgoing: SynInfo[];
  recent_synapse_events: EventItem[];
  activity_trace: { steps: number[]; activation: number[] };
  lifetime_step: number;
  engine_kind?: string;
  position_um?: number[];
  microcircuit?: Record<string, number | string>;
}

export interface PathwayResult {
  mode: string;
  source_id: number;
  target_id?: number;
  nodes: number[];
  edges: number[][];
  upstream_nodes?: number[];
  downstream_nodes?: number[];
  paths?: { nodes: number[]; edges: number[][]; cost: number; wire_length: number }[];
  metric?: string;
  truncated?: boolean;
}
