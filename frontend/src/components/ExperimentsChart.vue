<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'
import type { ExperimentRow } from '../api'

const props = defineProps<{ rows: ExperimentRow[]; active?: boolean }>()

const chartEl = ref<HTMLDivElement | null>(null)
let chart: echarts.ECharts | null = null
let resizeObserver: ResizeObserver | null = null

const toPct = (v: number | null | undefined) =>
  v == null ? 0 : Number((v * 100).toFixed(2))

const render = () => {
  if (!chartEl.value) return
  if (chartEl.value.clientWidth === 0 || chartEl.value.clientHeight === 0) return
  if (!chart) chart = echarts.init(chartEl.value)

  const names = props.rows.map((r) => r.display_name || r.name)
  const manyBars = names.length > 6

  chart.setOption(
    {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        backgroundColor: 'rgba(15, 23, 42, 0.94)',
        borderColor: '#334155',
        textStyle: { color: '#f8fafc', fontSize: 12 },
        formatter: (params: any[]) => {
          if (!params?.length) return ''
          const idx = params[0].dataIndex
          const row = props.rows[idx]
          const title = row?.display_name || row?.name || ''
          const lines = [`<div style="font-weight:600;margin-bottom:6px">${title}</div>`]
          for (const p of params) {
            lines.push(
              `<div style="display:flex;justify-content:space-between;gap:16px">
                <span>${p.marker}${p.seriesName}</span>
                <b>${Number(p.value).toFixed(2)}%</b>
              </div>`
            )
          }
          const extras: string[] = []
          if (row?.count != null) extras.push(`样本数: ${row.count}`)
          if (row?.mean_boundary_error_sec != null) {
            extras.push(`边界误差: ${row.mean_boundary_error_sec.toFixed(2)}s`)
          }
          if (row?.mean_frames != null) extras.push(`平均帧数: ${row.mean_frames.toFixed(1)}`)
          if (extras.length) {
            lines.push(
              `<div style="margin-top:6px;padding-top:6px;border-top:1px solid #334155;color:#cbd5e1;font-size:11px">${extras.join(' · ')}</div>`
            )
          }
          return lines.join('')
        },
      },
      legend: {
        top: 6,
        itemWidth: 14,
        itemHeight: 10,
        data: ['Mean tIoU', 'R@0.3', 'R@0.5', 'R@0.7'],
        textStyle: { color: '#334155', fontSize: 12 },
      },
      grid: { left: 52, right: 20, top: 48, bottom: manyBars ? 68 : 44 },
      xAxis: {
        type: 'category',
        data: names,
        axisTick: { alignWithLabel: true },
        axisLine: { lineStyle: { color: '#cbd5e1' } },
        axisLabel: {
          interval: 0,
          rotate: manyBars ? 18 : 0,
          color: '#334155',
          fontSize: 12,
          margin: 10,
        },
      },
      yAxis: {
        type: 'value',
        name: '得分 (%)',
        nameTextStyle: { color: '#64748b', fontSize: 12 },
        max: 100,
        splitLine: { lineStyle: { color: '#e2e8f0', type: 'dashed' } },
        axisLabel: { color: '#64748b', formatter: '{value}%' },
      },
      series: [
        {
          name: 'Mean tIoU',
          type: 'bar',
          barMaxWidth: 28,
          itemStyle: { color: '#64748b', borderRadius: [4, 4, 0, 0] },
          label: {
            show: !manyBars,
            position: 'top',
            fontSize: 10,
            color: '#475569',
            formatter: (p: any) => `${Number(p.value).toFixed(1)}%`,
          },
          data: props.rows.map((r) => toPct(r.mean_tiou)),
        },
        {
          name: 'R@0.3',
          type: 'bar',
          barMaxWidth: 28,
          itemStyle: { color: '#3b82f6', borderRadius: [4, 4, 0, 0] },
          label: {
            show: !manyBars,
            position: 'top',
            fontSize: 10,
            color: '#1d4ed8',
            formatter: (p: any) => `${Number(p.value).toFixed(1)}%`,
          },
          data: props.rows.map((r) => toPct(r['R@0.3'])),
        },
        {
          name: 'R@0.5',
          type: 'bar',
          barMaxWidth: 28,
          itemStyle: { color: '#10b981', borderRadius: [4, 4, 0, 0] },
          label: {
            show: !manyBars,
            position: 'top',
            fontSize: 10,
            color: '#047857',
            formatter: (p: any) => `${Number(p.value).toFixed(1)}%`,
          },
          data: props.rows.map((r) => toPct(r['R@0.5'])),
        },
        {
          name: 'R@0.7',
          type: 'bar',
          barMaxWidth: 28,
          itemStyle: { color: '#f59e0b', borderRadius: [4, 4, 0, 0] },
          label: {
            show: !manyBars,
            position: 'top',
            fontSize: 10,
            color: '#b45309',
            formatter: (p: any) => `${Number(p.value).toFixed(1)}%`,
          },
          data: props.rows.map((r) => toPct(r['R@0.7'])),
        },
      ],
    },
    true
  )
}

const handleResize = () => {
  if (!chartEl.value || chartEl.value.clientWidth === 0) return
  if (!chart) {
    render()
  } else {
    chart.resize()
  }
}

onMounted(() => {
  if (typeof ResizeObserver !== 'undefined' && chartEl.value) {
    resizeObserver = new ResizeObserver(() => {
      if (chartEl.value && chartEl.value.clientWidth > 0) {
        if (!chart) render()
        else chart.resize()
      }
    })
    resizeObserver.observe(chartEl.value)
  }
  window.addEventListener('resize', handleResize)
  nextTick(render)
})

watch(() => props.rows, () => nextTick(render), { deep: true })
watch(
  () => props.active,
  (isActive) => {
    if (isActive) {
      nextTick(() => {
        render()
        chart?.resize()
      })
    }
  }
)

onBeforeUnmount(() => {
  window.removeEventListener('resize', handleResize)
  resizeObserver?.disconnect()
  chart?.dispose()
})
</script>

<template>
  <div ref="chartEl" style="width: 100%; height: 380px" />
</template>
