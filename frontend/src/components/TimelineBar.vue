<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  duration: number
  currentTime: number
  predStart?: number | null
  predEnd?: number | null
  gtStart?: number | null
  gtEnd?: number | null
  tiou?: number | null
}>()

const emit = defineEmits<{ (e: 'seek', timeSec: number): void }>()

const pct = (t: number) => `${Math.max(0, Math.min(100, (t / Math.max(props.duration, 0.01)) * 100))}%`

const predStyle = computed(() => {
  if (props.predStart == null || props.predEnd == null || props.predEnd <= props.predStart) return null
  return {
    left: pct(props.predStart),
    width: `${Math.max(1.5, ((props.predEnd - props.predStart) / Math.max(props.duration, 0.01)) * 100)}%`,
  }
})

const gtStyle = computed(() => {
  if (props.gtStart == null || props.gtEnd == null || props.gtEnd <= props.gtStart) return null
  return {
    left: pct(props.gtStart),
    width: `${Math.max(1.5, ((props.gtEnd - props.gtStart) / Math.max(props.duration, 0.01)) * 100)}%`,
  }
})

const onTrackClick = (e: MouseEvent) => {
  const el = e.currentTarget as HTMLElement
  const rect = el.getBoundingClientRect()
  const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
  emit('seek', ratio * props.duration)
}

const ticks = computed(() => [0, 0.25, 0.5, 0.75, 1].map((r) => (r * props.duration).toFixed(1) + 's'))
</script>

<template>
  <div class="timeline-wrap">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px">
      <div style="font-size: 13px; font-weight: 600">
        时间轴可视化（总时长 {{ duration.toFixed(2) }}s，当前 {{ currentTime.toFixed(2) }}s）
      </div>
      <div style="display: flex; gap: 10px; align-items: center; font-size: 12px">
        <el-tag v-if="predStart != null && predEnd != null" type="primary" size="small" style="cursor: pointer"
                @click="emit('seek', predStart!)">
          预测 [{{ predStart.toFixed(2) }}s, {{ predEnd.toFixed(2) }}s]（点击跳转）
        </el-tag>
        <el-tag v-if="gtStart != null && gtEnd != null" type="success" size="small" style="cursor: pointer"
                @click="emit('seek', gtStart!)">
          真实 [{{ gtStart.toFixed(2) }}s, {{ gtEnd.toFixed(2) }}s]
        </el-tag>
        <el-tag v-if="tiou != null" type="warning" size="small" effect="dark">
          tIoU = {{ tiou.toFixed(4) }}
        </el-tag>
      </div>
    </div>

    <div class="timeline-track" @click="onTrackClick">
      <div
        v-if="predStyle"
        class="timeline-bar pred"
        :style="predStyle"
        :title="`预测区间: ${predStart?.toFixed(2)}s - ${predEnd?.toFixed(2)}s（点击跳转）`"
        @click.stop="emit('seek', predStart!)"
      />
      <div
        v-if="gtStyle"
        class="timeline-bar gt"
        :style="gtStyle"
        :title="`真实区间: ${gtStart?.toFixed(2)}s - ${gtEnd?.toFixed(2)}s`"
        @click.stop="emit('seek', gtStart!)"
      />
      <div class="timeline-playhead" :style="{ left: pct(currentTime) }" />
    </div>

    <div class="timeline-ticks">
      <span v-for="t in ticks" :key="t">{{ t }}</span>
    </div>
  </div>
</template>
