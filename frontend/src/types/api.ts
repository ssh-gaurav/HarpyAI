export interface HealthResponse {
  status: "ok";
  model_loaded: boolean;
  model_name: string;
  capturing: boolean;
}

export interface InterfaceInfo {
  name: string;
  description: string;
  ip: string;
}

export interface ModelInfo {
  model_name: string;
  num_features: number;
  classes: string[];
  bot_threshold: number;
  anomaly_audit: boolean;
  experimental_notice: string;
}

export interface CaptureStatus {
  running: boolean;
  interface: string | null;
  model_name: string;
  started_at_utc: string | null;
  last_error: string | null;
}

export interface LiveStats {
  mode: string;
  model_name: string;
  captured_packets: number;
  enqueued_packets: number;
  dropped_packets: number;
  ignored_packets: number;
  completed_flows: number;
  valid_flows: number;
  rejected_flows: number;
  benign_predictions: number;
  attack_predictions: number;
  mean_batch_latency_ms: number;
  packets_per_sec: number;
  flows_per_sec: number;
  elapsed_seconds: number;
}

export interface AlertRecord {
  id?: number;
  session_id?: number | null;
  predicted_at_utc: string;
  flow_start_us: number;
  flow_end_us: number;
  flow_duration_us: number;
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: number;
  model_name: string;
  is_attack: boolean;
  predicted_label: string;
  confidence: number;
  processing_latency_ms: number;
  probabilities: Record<string, number>;
}

export interface CaptureSession {
  id: number;
  interface: string;
  model_name: string;
  started_at_utc: string;
  ended_at_utc: string | null;
  status: string;
  captured_packets: number;
  dropped_packets: number;
  completed_flows: number;
  valid_flows: number;
  rejected_flows: number;
  benign_predictions: number;
  attack_predictions: number;
  last_error: string | null;
}

export interface SingleFlowPrediction {
  is_attack: boolean;
  predicted_label: string;
  confidence: number;
  probabilities: Record<string, number>;
  latency_ms: number;
  validation: Record<string, number>;
}

export interface CSVPredictionSummary {
  model_name: string;
  validation_stats: Record<string, number>;
  elapsed_ms: number;
  label_counts: Record<string, number>;
  sample_predictions: Array<{
    predicted_label: string;
    is_attack: boolean;
    confidence: number;
  }>;
}
