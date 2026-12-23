<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { api, type ExperimentGroup, type ExperimentRow, type ModelInfo, type TaskResult, type VideoUploadResponse } from './api'
import TimelineBar from './components/TimelineBar.vue'
import ExperimentsChart from './components/ExperimentsChart.vue'

const activeTab = ref('workspace')
const health = ref<any>(null)
const models = ref<ModelInfo[]>([])
const experiments = ref<ExperimentRow[]>([])
const experimentGroups = ref<ExperimentGroup[]>([])
const selectedExpGroup = ref<string>('cloud_4090_main')
const hasInitializedModel = ref(false)
const history = ref<TaskResult[]>([])

const formatPct = (v: number | null | undefined) => (v == null ? '-' : `${(v * 100).toFixed(2)}%`)
const formatSec = (v: number | null | undefined) => (v == null || v <= 0 ? '-' : `${v.toFixed(2)} s`)
const formatErr = (v: number | null | undefined) => (v == null ? '-' : `${v.toFixed(2)} s`)

const filteredExperiments = computed(() => {
  if (!experimentGroups.value.length || !selectedExpGroup.value) return experiments.value
  return experiments.value.filter((r) => (r.group || 'other') === selectedExpGroup.value)
})

const hasSamplingMetrics = computed(() =>
  filteredExperiments.value.some((r) => r.mean_frames != null || r.max_peak_vram_mb != null)
)

const bestMetric = (key: 'mean_tiou' | 'R@0.3' | 'R@0.5' | 'R@0.7') => {
  const valid = filteredExperiments.value.filter((r) => r[key] != null)
  if (!valid.length) return null
  return valid.reduce((a, b) => ((b[key] as number) > (a[key] as number) ? b : a))
}

const bestIoURow = computed(() => bestMetric('mean_tiou'))
const bestR05Row = computed(() => bestMetric('R@0.5'))
const bestR03Row = computed(() => bestMetric('R@0.3'))
const lowestErrRow = computed(() => {
  const valid = filteredExperiments.value.filter((r) => r.mean_boundary_error_sec != null)
  if (!valid.length) return null
  return valid.reduce((a, b) =>
    (b.mean_boundary_error_sec as number) < (a.mean_boundary_error_sec as number) ? b : a
  )
})
const r05GainText = computed(() => {
  if (selectedExpGroup.value !== 'cloud_4090_main') return null
  const base = filteredExperiments.value.find((r) => (r.display_name || '').startsWith('Baseline'))
  const best = bestR05Row.value
  if (!base || !best || base['R@0.5'] == null || best['R@0.5'] == null) return null
  const diff = (best['R@0.5'] - base['R@0.5']) * 100
  return `较 Baseline +${diff.toFixed(2)} pp`
})

const isBest = (row: ExperimentRow, key: 'mean_tiou' | 'R@0.3' | 'R@0.5' | 'R@0.7') => {
  const val = row[key]
  if (val == null) return false
  const valid = filteredExperiments.value.map((r) => r[key]).filter((v): v is number => v != null)
  if (valid.length < 2) return false
  const maxVal = Math.max(...valid)
  return Math.abs(val - maxVal) < 1e-6
}

// Workspace state
const uploading = ref(false)
const uploadedVideo = ref<VideoUploadResponse | null>(null)
const videoEl = ref<HTMLVideoElement | null>(null)
const currentTime = ref(0)
const query = ref('A person opens the door.')
const selectedModel = ref('baseline')
const samplingMode = ref<'fixed' | 'dynamic'>('fixed')
const fps = ref(1.0)
const gtStart = ref<number | undefined>(undefined)
const gtEnd = ref<number | undefined>(undefined)

const predicting = ref(false)
const currentTask = ref<TaskResult | null>(null)

const loadOverview = async () => {
  try {
    const [h, m, e, hist] = await Promise.all([
      api.health(),
      api.listModels(),
      api.compareExperiments(),
      api.getHistory(30),
    ])
    health.value = h
    models.value = m
    if (!hasInitializedModel.value && selectedModel.value === 'baseline') {
      const preferred = m.find((item) => item.key === 'grpo:cloud_iou_only:final:policy' && item.available)
      if (preferred) selectedModel.value = preferred.key
      hasInitializedModel.value = true
    }
    experiments.value = e.rows
    experimentGroups.value = e.groups || []
    if (
      experimentGroups.value.length &&
      !experimentGroups.value.some((g) => g.key === selectedExpGroup.value)
    ) {
      selectedExpGroup.value = experimentGroups.value[0].key
    }
    history.value = hist
  } catch (err: any) {
    ElMessage.warning(`后端连接提示：${err?.message || '请确认 FastAPI 服务已启动 (127.0.0.1:8000)'}`)
  }
}

const onFileChange = async (file: any) => {
  const raw: File | undefined = file?.raw
  if (!raw) return
  uploading.value = true
  try {
    const res = await api.uploadVideo(raw)
    uploadedVideo.value = res
    currentTask.value = null
    currentTime.value = 0
    ElMessage.success(`视频上传成功：${res.filename}（${res.duration.toFixed(2)}s）`)
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail || '视频上传失败')
  } finally {
    uploading.value = false
  }
}

const seekVideo = (t: number) => {
  if (videoEl.value) {
    videoEl.value.currentTime = t
    videoEl.value.play().catch(() => {})
  }
}

const pollTask = async (taskId: string) => {
  while (true) {
    const res = await api.getResult(taskId)
    currentTask.value = res
    if (res.status === 'completed' || res.status === 'failed') break
    await new Promise((r) => setTimeout(r, 1200))
  }
  history.value = await api.getHistory(30)
}

const runPredict = async () => {
  if (!uploadedVideo.value) {
    ElMessage.warning('请先上传视频')
    return
  }
  if (!query.value.trim()) {
    ElMessage.warning('请输入自然语言动作描述')
    return
  }
  predicting.value = true
  try {
    const created = await api.predict({
      video_id: uploadedVideo.value.video_id,
      query: query.value.trim(),
      model_key: selectedModel.value,
      sampling_mode: samplingMode.value,
      fps: fps.value,
      gt_start: gtStart.value ?? null,
      gt_end: gtEnd.value ?? null,
    })
    await pollTask(created.task_id)
    if (currentTask.value?.status === 'completed') {
      ElMessage.success(`定位完成（耗时 ${currentTask.value.latency_sec?.toFixed(2)}s）`)
    } else if (currentTask.value?.status === 'failed') {
      ElMessage.error(currentTask.value.error_message || '推理失败')
    }
  } catch (err: any) {
    ElMessage.error(err?.response?.data?.detail || '请求预测失败')
  } finally {
    predicting.value = false
  }
}

const inspectHistoryRow = (row: TaskResult) => {
  currentTask.value = row
  if (row.stream_url && row.duration) {
    uploadedVideo.value = {
      video_id: row.video_id,
      filename: row.filename || row.video_id,
      duration: row.duration,
      fps: row.fps,
      width: 0,
      height: 0,
      total_frames: 0,
      codec: null,
      file_size_bytes: 0,
      stream_url: row.stream_url,
    }
  }
  query.value = row.query
  activeTab.value = 'workspace'
}

onMounted(loadOverview)
</script>

<template>
  <div>
    <header class="app-header">
      <div>
        <div class="brand-title">TVG-Qwen3VL 细粒度视频时间片段定位平台</div>
        <div class="brand-sub">Fine-grained Temporal Video Grounding · Qwen3-VL-2B-Instruct + LoRA SFT + GRPO</div>
      </div>
      <div style="display: flex; gap: 10px; align-items: center">
        <el-tag :type="health?.status === 'ok' ? 'success' : 'info'" effect="dark">
          {{ health?.status === 'ok' ? '后端在线' : '检测中' }}
        </el-tag>
        <el-button size="small" plain @click="loadOverview">刷新状态</el-button>
      </div>
    </header>

    <main class="container">
      <el-tabs v-model="activeTab" type="border-card" style="border-radius: 12px; overflow: hidden">
        <el-tab-pane label="视频定位工作台" name="workspace">
          <div style="display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px">
            <div>
              <div class="section-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px">
                  <h3 style="margin: 0">视频播放与预览</h3>
                  <el-upload :auto-upload="false" :show-file-list="false" accept=".mp4,.avi,.mov,.mkv,.webm" :on-change="onFileChange">
                    <el-button type="primary" :loading="uploading">上传完整视频</el-button>
                  </el-upload>
                </div>

                <div v-if="uploadedVideo">
                  <video
                    ref="videoEl"
                    :src="uploadedVideo.stream_url"
                    controls
                    style="width: 100%; max-height: 390px; border-radius: 8px; background: #000"
                    @timeupdate="(e: any) => (currentTime = e.target.currentTime || 0)"
                  />
                  <div style="margin-top: 8px; font-size: 12px; color: #64748b">
                    文件：{{ uploadedVideo.filename }} · 时长：{{ uploadedVideo.duration.toFixed(2) }}s
                    <span v-if="uploadedVideo.width"> · 分辨率：{{ uploadedVideo.width }}×{{ uploadedVideo.height }}</span>
                    <span v-if="uploadedVideo.codec"> · 编码：{{ uploadedVideo.codec }}</span>
                  </div>

                  <TimelineBar
                    :duration="uploadedVideo.duration"
                    :current-time="currentTime"
                    :pred-start="currentTask?.pred_start"
                    :pred-end="currentTask?.pred_end"
                    :gt-start="currentTask?.gt_start ?? gtStart"
                    :gt-end="currentTask?.gt_end ?? gtEnd"
                    :tiou="currentTask?.tiou"
                    @seek="seekVideo"
                  />
                </div>
                <el-empty v-else description="请上传 MP4 / AVI / MOV / MKV / WebM 视频开始定位" :image-size="90" />
              </div>
            </div>

            <div>
              <div class="section-card">
                <h3 style="margin: 0 0 14px">定位参数配置</h3>
                <el-form label-position="top">
                  <el-form-item label="自然语言动作描述（Query）">
                    <el-input v-model="query" type="textarea" :rows="3" placeholder="例如：A person opens the refrigerator." />
                  </el-form-item>
                  <el-form-item label="模型选择（自动发现本地 LoRA 权重）">
                    <el-select v-model="selectedModel" style="width: 100%">
                      <el-option v-for="m in models" :key="m.key" :value="m.key" :label="m.label" :disabled="!m.available" />
                    </el-select>
                  </el-form-item>
                  <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px">
                    <el-form-item label="抽帧策略">
                      <el-select v-model="samplingMode" style="width: 100%">
                        <el-option value="fixed" label="固定频率采样" />
                        <el-option value="dynamic" label="动态粗到细采样" />
                      </el-select>
                    </el-form-item>
                    <el-form-item label="采样 FPS">
                      <el-select v-model="fps" style="width: 100%" :disabled="samplingMode === 'dynamic'">
                        <el-option :value="0.5" label="0.5 FPS" />
                        <el-option :value="1.0" label="1.0 FPS (默认)" />
                        <el-option :value="2.0" label="2.0 FPS" />
                        <el-option :value="4.0" label="4.0 FPS" />
                      </el-select>
                    </el-form-item>
                  </div>
                  <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 12px">
                    <el-form-item label="真实开始时间（可选，秒）">
                      <el-input-number v-model="gtStart" :min="0" :precision="2" style="width: 100%" />
                    </el-form-item>
                    <el-form-item label="真实结束时间（可选，秒）">
                      <el-input-number v-model="gtEnd" :min="0" :precision="2" style="width: 100%" />
                    </el-form-item>
                  </div>
                  <el-button type="primary" size="large" style="width: 100%" :loading="predicting" @click="runPredict">
                    {{ predicting ? '模型推理中...' : '开始时间定位' }}
                  </el-button>
                </el-form>
              </div>

              <div v-if="currentTask" class="section-card">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px">
                  <h3 style="margin: 0">定位结果</h3>
                  <el-tag :type="currentTask.status === 'completed' ? 'success' : currentTask.status === 'failed' ? 'danger' : 'warning'">
                    {{ currentTask.status }}
                  </el-tag>
                </div>
                <div class="metric-grid">
                  <div class="metric-box">
                    <div class="metric-label">预测开始 (s)</div>
                    <div class="metric-value">{{ currentTask.pred_start ?? '-' }}</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">预测结束 (s)</div>
                    <div class="metric-value">{{ currentTask.pred_end ?? '-' }}</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">tIoU</div>
                    <div class="metric-value">{{ currentTask.tiou != null ? currentTask.tiou.toFixed(4) : '-' }}</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">耗时 (s)</div>
                    <div class="metric-value">{{ currentTask.latency_sec != null ? currentTask.latency_sec.toFixed(2) : '-' }}</div>
                  </div>
                </div>
                <div style="margin-top: 10px; font-size: 12px; color: #475569">
                  帧数：{{ currentTask.num_frames ?? '-' }} · 峰值显存：{{ currentTask.peak_vram_mb ?? '-' }} MB · JSON 合法：{{ currentTask.json_valid }} · 时间合法：{{ currentTask.time_valid }}
                </div>
                <pre style="margin-top: 10px; background: #0f172a; color: #e2e8f0; padding: 10px 12px; border-radius: 8px; font-size: 12px; overflow-x: auto">{{ currentTask.raw_output || currentTask.error_message || '等待输出...' }}</pre>
              </div>
            </div>
          </div>
        </el-tab-pane>

        <el-tab-pane label="实验指标对比" name="experiments">
          <div class="section-card">
            <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 14px">
              <div>
                <h3 style="margin: 0">真实实验结果对比（直接读取 experiments/ JSON）</h3>
                <div style="font-size: 12px; color: #64748b; margin-top: 4px">
                  已自动去重并按数据集与硬件口径分组，仅展示真实落盘评测结果
                </div>
              </div>
              <el-radio-group v-if="experimentGroups.length" v-model="selectedExpGroup" size="small">
                <el-radio-button v-for="g in experimentGroups" :key="g.key" :value="g.key">
                  {{ g.label }} ({{ g.count }})
                </el-radio-button>
              </el-radio-group>
            </div>

            <div v-if="filteredExperiments.length" class="metric-grid" style="margin-bottom: 16px">
              <div class="metric-box">
                <div class="metric-label">最佳 Mean tIoU</div>
                <div class="metric-value" style="color: #0f172a">{{ formatPct(bestIoURow?.mean_tiou) }}</div>
                <div style="font-size: 11px; color: #64748b; margin-top: 2px">{{ bestIoURow?.display_name || bestIoURow?.name || '-' }}</div>
              </div>
              <div class="metric-box">
                <div class="metric-label">最佳 R@0.5</div>
                <div class="metric-value" style="color: #059669">{{ formatPct(bestR05Row?.['R@0.5']) }}</div>
                <div style="font-size: 11px; color: #64748b; margin-top: 2px">
                  {{ r05GainText || bestR05Row?.display_name || bestR05Row?.name || '-' }}
                </div>
              </div>
              <div class="metric-box">
                <div class="metric-label">最佳 R@0.3</div>
                <div class="metric-value" style="color: #2563eb">{{ formatPct(bestR03Row?.['R@0.3']) }}</div>
                <div style="font-size: 11px; color: #64748b; margin-top: 2px">{{ bestR03Row?.display_name || bestR03Row?.name || '-' }}</div>
              </div>
              <div class="metric-box">
                <div class="metric-label">最低平均边界误差</div>
                <div class="metric-value" style="color: #d97706">{{ formatErr(lowestErrRow?.mean_boundary_error_sec) }}</div>
                <div style="font-size: 11px; color: #64748b; margin-top: 2px">{{ lowestErrRow?.display_name || lowestErrRow?.name || '-' }}</div>
              </div>
            </div>

            <ExperimentsChart
              v-if="filteredExperiments.length"
              :rows="filteredExperiments"
              :active="activeTab === 'experiments'"
            />
            <el-empty v-else description="暂无实验汇总文件" />

            <el-table :data="filteredExperiments" stripe border style="margin-top: 16px" size="small">
              <el-table-column label="实验配置 / 模型版本" min-width="200">
                <template #default="{ row }">
                  <el-tooltip :content="row.id" placement="top" :show-after="300">
                    <span style="font-weight: 600; color: #0f172a">{{ row.display_name || row.name }}</span>
                  </el-tooltip>
                </template>
              </el-table-column>
              <el-table-column prop="count" label="样本数" width="76" align="center" />
              <el-table-column label="Mean tIoU" width="102" align="right">
                <template #default="{ row }">
                  <span :style="isBest(row, 'mean_tiou') ? 'color:#059669;font-weight:700' : ''">
                    {{ formatPct(row.mean_tiou) }}
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="R@0.3" width="90" align="right">
                <template #default="{ row }">
                  <span :style="isBest(row, 'R@0.3') ? 'color:#059669;font-weight:700' : ''">
                    {{ formatPct(row['R@0.3']) }}
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="R@0.5" width="90" align="right">
                <template #default="{ row }">
                  <span :style="isBest(row, 'R@0.5') ? 'color:#059669;font-weight:700' : ''">
                    {{ formatPct(row['R@0.5']) }}
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="R@0.7" width="90" align="right">
                <template #default="{ row }">
                  <span :style="isBest(row, 'R@0.7') ? 'color:#059669;font-weight:700' : ''">
                    {{ formatPct(row['R@0.7']) }}
                  </span>
                </template>
              </el-table-column>
              <el-table-column label="边界误差" width="92" align="right">
                <template #default="{ row }">{{ formatErr(row.mean_boundary_error_sec) }}</template>
              </el-table-column>
              <el-table-column label="时间合法率" width="100" align="right">
                <template #default="{ row }">{{ formatPct(row.time_valid_rate) }}</template>
              </el-table-column>
              <el-table-column label="JSON合法率" width="102" align="right">
                <template #default="{ row }">{{ formatPct(row.json_valid_rate) }}</template>
              </el-table-column>
              <el-table-column label="均耗时" width="88" align="right">
                <template #default="{ row }">{{ formatSec(row.mean_latency_sec) }}</template>
              </el-table-column>
              <el-table-column v-if="hasSamplingMetrics" label="平均帧数" width="88" align="right">
                <template #default="{ row }">{{ row.mean_frames != null ? row.mean_frames.toFixed(1) : '-' }}</template>
              </el-table-column>
              <el-table-column v-if="hasSamplingMetrics" label="峰值显存" width="102" align="right">
                <template #default="{ row }">
                  {{ row.max_peak_vram_mb != null ? `${Math.round(row.max_peak_vram_mb)} MB` : '-' }}
                </template>
              </el-table-column>
            </el-table>
          </div>
        </el-tab-pane>

        <el-tab-pane label="历史推理记录" name="history">
          <div class="section-card">
            <h3 style="margin: 0 0 12px">历史任务记录</h3>
            <el-table :data="history" stripe size="small">
              <el-table-column prop="task_id" label="Task ID" width="145" />
              <el-table-column prop="filename" label="视频文件" min-width="140" />
              <el-table-column prop="query" label="描述" min-width="200" show-overflow-tooltip />
              <el-table-column prop="model_key" label="模型" width="130" />
              <el-table-column prop="status" label="状态" width="100" />
              <el-table-column label="预测区间" width="140">
                <template #default="{ row }">
                  {{ row.pred_start != null && row.pred_end != null ? `${row.pred_start.toFixed(2)} - ${row.pred_end.toFixed(2)}s` : '-' }}
                </template>
              </el-table-column>
              <el-table-column prop="tiou" label="tIoU" width="85" />
              <el-table-column label="操作" width="90">
                <template #default="{ row }">
                  <el-button link type="primary" @click="inspectHistoryRow(row)">查看</el-button>
                </template>
              </el-table-column>
            </el-table>
          </div>
        </el-tab-pane>

        <el-tab-pane label="系统概览" name="system">
          <div class="section-card">
            <h3 style="margin: 0 0 12px">硬件与服务状态</h3>
            <div v-if="health" class="metric-grid">
              <div class="metric-box">
                <div class="metric-label">PyTorch</div>
                <div class="metric-value" style="font-size: 16px">{{ health.system.torch_version }}</div>
              </div>
              <div class="metric-box">
                <div class="metric-label">CUDA 可用</div>
                <div class="metric-value" style="font-size: 16px">{{ health.system.cuda_available ? `Yes (${health.system.cuda_version})` : 'No' }}</div>
              </div>
              <div class="metric-box">
                <div class="metric-label">GPU 显存</div>
                <div class="metric-value" style="font-size: 16px">
                  {{ health.system.gpus?.[0] ? `${Math.round(health.system.gpus[0].free_vram_mb)} / ${Math.round(health.system.gpus[0].total_vram_mb)} MB` : 'N/A' }}
                </div>
              </div>
              <div class="metric-box">
                <div class="metric-label">当前已加载模型</div>
                <div class="metric-value" style="font-size: 16px">{{ health.loaded_model || '未加载（按需懒加载）' }}</div>
              </div>
            </div>
          </div>
        </el-tab-pane>
      </el-tabs>
    </main>
  </div>
</template>
