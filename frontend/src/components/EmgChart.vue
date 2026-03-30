<template>
  <div ref="chartRef" class="emg-chart"></div>
</template>

<script setup>
/**
 * EMG 波形图组件
 * 使用 ECharts 绘制 8 通道 EMG 信号 + 当前帧标线
 * 每个通道一条独立颜色的线，带图例
 */
import { ref, watch, onMounted, onBeforeUnmount } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  channels: { type: Array, default: null },       // (C, T)
  channelNames: { type: Array, default: null },   // channel labels
  currentFrame: { type: Number, default: 0 },
  maxFrame: { type: Number, default: 0 },         // 播放器最大帧数
  legendSelected: { type: Object, default: null }, // 图例选中状态（联动用）
})

const emit = defineEmits(['legend-changed'])

const chartRef = ref(null)
let chart = null
let emgDataLen = 0

// 8 通道配色
const CHANNEL_COLORS = [
  '#ef4444', // 三角肌 - red
  '#f97316', // 肱二头肌 - orange
  '#eab308', // 腹直肌 - yellow
  '#22c55e', // 股直肌 - green
  '#06b6d4', // 胫骨前肌 - cyan
  '#3b82f6', // 斜方肌中束 - blue
  '#8b5cf6', // 股二头肌 - violet
  '#ec4899', // 腓肠肌外侧头 - pink
]

function renderChart() {
  if (!chartRef.value || !props.channels || !props.channels.length) return

  if (!chart) {
    chart = echarts.init(chartRef.value)
    chart.on('legendselectchanged', (params) => {
      if (!ignoreNextLegendEvent) {
        emit('legend-changed', params.selected)
      }
    })
  }

  const totalLen = props.channels[0].length
  emgDataLen = totalLen
  const xData = Array.from({ length: totalLen }, (_, i) => i)

  const series = props.channels.map((ch, idx) => ({
    name: (props.channelNames && props.channelNames[idx]) || `Ch${idx + 1}`,
    type: 'line',
    data: ch,
    symbol: 'none',
    lineStyle: {
      color: CHANNEL_COLORS[idx % CHANNEL_COLORS.length],
      width: 1.2,
    },
    itemStyle: {
      color: CHANNEL_COLORS[idx % CHANNEL_COLORS.length],
    },
  }))

  chart.setOption({
    grid: { left: 8, right: 8, top: 28, bottom: 8, containLabel: false },
    legend: {
      show: true,
      top: 0,
      left: 'center',
      textStyle: { color: '#94a3b8', fontSize: 9 },
      itemWidth: 12,
      itemHeight: 2,
      itemGap: 6,
    },
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#ffffff',
      borderColor: '#3b82f6',
      textStyle: { color: '#1e293b', fontSize: 11 },
    },
    xAxis: { type: 'category', data: xData, show: false },
    yAxis: { type: 'value', show: false },
    series,
  }, true)

  updateMarkLine()
}

function getMappedFrame() {
  if (!emgDataLen || !props.maxFrame) return props.currentFrame
  return Math.round(props.currentFrame / props.maxFrame * (emgDataLen - 1))
}

function updateMarkLine() {
  if (!chart || !props.channels || !emgDataLen) return
  const mapped = getMappedFrame()
  const px = chart.convertToPixel({ xAxisIndex: 0 }, mapped)
  if (px == null || isNaN(px)) return
  const grid = chart.getModel().getComponent('grid', 0)
  const rect = grid.coordinateSystem.getRect()
  chart.setOption({
    graphic: [{
      type: 'line',
      id: 'frameLine',
      shape: { x1: px, y1: rect.y, x2: px, y2: rect.y + rect.height },
      style: { stroke: '#f59e0b', lineWidth: 2 },
      silent: true,
      z: 100,
    }],
  })
}

watch(() => props.channels, renderChart, { deep: false })
watch(() => props.currentFrame, updateMarkLine)

// 联动：外部传入的图例选中状态变化时，同步到本图
let ignoreNextLegendEvent = false
watch(() => props.legendSelected, (sel) => {
  if (!chart || !sel) return
  ignoreNextLegendEvent = true
  chart.dispatchAction({ type: 'legendSelect', batch: [] }) // no-op to ensure ready
  for (const [name, selected] of Object.entries(sel)) {
    chart.dispatchAction({
      type: selected ? 'legendSelect' : 'legendUnSelect',
      name,
    })
  }
  ignoreNextLegendEvent = false
}, { deep: true })

onMounted(() => {
  renderChart()
  const ro = new ResizeObserver(() => {
    if (chart) chart.resize()
  })
  if (chartRef.value) ro.observe(chartRef.value)
})

onBeforeUnmount(() => {
  if (chart) { chart.dispose(); chart = null }
})
</script>

<style scoped>
.emg-chart {
  width: 100%;
  height: calc(100% - 28px);
}
</style>
