import axios from 'axios'

const client = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

export interface VideoUploadResponse {
  video_id: string
  filename: string
  duration: number
  fps: number
  width: number
  height: number
  total_frames: number
  codec: string | null
  file_size_bytes: number
  stream_url: string
}

export interface ModelInfo {
  key: string
  label: string
  kind: string
  adapter_path: string | null
  available: boolean
  loaded: boolean
}

export interface TaskResult {
  task_id: string
  video_id: string
  filename?: string | null
  duration?: number | null
  stream_url?: string | null
  query: string
  model_key: string
  sampling_mode: string
  fps: number
  status: 'pending' | 'running' | 'completed' | 'failed'
  pred_start?: number | null
  pred_end?: number | null
  gt_start?: number | null
  gt_end?: number | null
  tiou?: number | null
  json_valid?: boolean | null
  time_valid?: boolean | null
  error_type?: string | null
  raw_output?: string | null
  sampled_timestamps?: number[] | null
  coarse_proposal?: number[] | null
  num_frames?: number | null
  latency_sec?: number | null
  peak_vram_mb?: number | null
  error_message?: string | null
  created_at?: string | null
  finished_at?: string | null
}

export interface ExperimentRow {
  id: string
  name: string
  display_name?: string
  group?: string
  group_label?: string
  category: string
  count: number | null
  mean_tiou: number | null
  'R@0.3': number | null
  'R@0.5': number | null
  'R@0.7': number | null
  json_valid_rate: number | null
  time_valid_rate: number | null
  mean_latency_sec: number | null
  mean_boundary_error_sec: number | null
  mean_frames?: number | null
  max_peak_vram_mb?: number | null
}

export interface ExperimentGroup {
  key: string
  label: string
  count: number
}

export const api = {
  async health() {
    return (await client.get('/health')).data
  },
  async listModels(): Promise<ModelInfo[]> {
    return (await client.get('/models')).data
  },
  async uploadVideo(file: File): Promise<VideoUploadResponse> {
    const fd = new FormData()
    fd.append('file', file)
    return (await client.post('/video/upload', fd, { timeout: 600000 })).data
  },
  async predict(payload: {
    video_id: string
    query: string
    model_key: string
    sampling_mode: 'fixed' | 'dynamic'
    fps: number
    gt_start?: number | null
    gt_end?: number | null
  }): Promise<{ task_id: string; status: string }> {
    return (await client.post('/tvg/predict', payload)).data
  },
  async getResult(taskId: string): Promise<TaskResult> {
    return (await client.get(`/tvg/result/${taskId}`)).data
  },
  async getHistory(limit = 30): Promise<TaskResult[]> {
    return (await client.get('/tvg/history', { params: { limit } })).data
  },
  async compareExperiments(): Promise<{ count: number; rows: ExperimentRow[]; groups?: ExperimentGroup[] }> {
    return (await client.get('/experiments/compare')).data
  },
}
