<template>
  <div class="app" @click="closeAllDropdowns">
    <!-- 顶部标题栏 -->
    <header class="app-header">
      <div class="header-left">
        <svg class="logo-icon" width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.2">
          <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
        </svg>
        <h1>动作差异对比平台</h1>
      </div>
    </header>

    <div class="app-body">
      <!-- 左侧动作列表 -->
      <nav class="action-panel">
        <div class="nav-title">动作列表</div>
        <div class="action-list">
          <button
            v-for="aid in actionIds"
            :key="aid"
            class="action-item"
            :class="{ active: selectedAction === aid }"
            @click="selectAction(aid)"
          >动作 {{ aid }}</button>
        </div>
      </nav>

      <!-- 中间主内容区 -->
      <main class="main-panel">
        <!-- Pose A / B 对比 -->
        <div class="pose-row">
          <div class="card pose-box">
            <div class="card-label">
              <span class="label-dot dot-a"></span>
              Pose A
              <span class="sample-info" v-if="pairData?.sample_a">{{ parseName(pairData.sample_a.name) }}</span>
              <button class="play-btn-inline" @click="togglePlayA">{{ playingA ? '⏸' : '▶' }}</button>
            </div>
            <SkeletonViewer
              :frames="pairData?.sample_a?.skeleton?.frames"
              :playing="playingA"
              :current-frame="frameA"
              @ended="playingA = false"
            />
          </div>
          <div class="card pose-box">
            <div class="card-label">
              <span class="label-dot dot-b"></span>
              Pose B
              <span class="sample-info" v-if="pairData?.sample_b">{{ parseName(pairData.sample_b.name) }}</span>
              <button class="play-btn-inline" @click="togglePlayB">{{ playingB ? '⏸' : '▶' }}</button>
            </div>
            <SkeletonViewer
              :frames="pairData?.sample_b?.skeleton?.frames"
              :playing="playingB"
              :current-frame="frameB"
              @ended="playingB = false"
            />
          </div>
        </div>

        <!-- EMG A / B 对比 -->
        <div class="emg-row">
          <div class="card emg-box">
            <div class="card-label"><span class="label-dot dot-a"></span>EMG A</div>
            <EmgChart
              :channels="pairData?.sample_a?.emg?.channels"
              :channel-names="pairData?.sample_a?.emg?.channel_names"
              :current-frame="frameA"
              :max-frame="maxFrame"
              :legend-selected="emgLegendSelected"
              @legend-changed="sel => emgLegendSelected = { ...sel }"
            />
          </div>
          <div class="card emg-box">
            <div class="card-label"><span class="label-dot dot-b"></span>EMG B</div>
            <EmgChart
              :channels="pairData?.sample_b?.emg?.channels"
              :channel-names="pairData?.sample_b?.emg?.channel_names"
              :current-frame="frameB"
              :max-frame="maxFrame"
              :legend-selected="emgLegendSelected"
              @legend-changed="sel => emgLegendSelected = { ...sel }"
            />
          </div>
        </div>

        <!-- 帧控制条 -->
        <div class="card frame-control">
          <button class="frame-btn" @click="prevFrame" title="上一帧">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M15.41 7.41L14 6l-6 6 6 6 1.41-1.41L10.83 12z"/></svg>
          </button>
          <button class="sync-play-btn" @click="toggleSyncPlay">
            <svg v-if="!syncPlaying" width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
            <svg v-else width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M6 19h4V5H6v14zm8-14v14h4V5h-4z"/></svg>
            <span :class="{ 'pause-text': syncPlaying }">{{ syncPlaying ? '暂停' : '同步播放' }}</span>
          </button>
          <div class="slider-wrap">
            <input type="range" class="frame-slider" :min="0" :max="maxFrame" v-model.number="currentFrame" />
            <div class="slider-progress" :style="{ width: maxFrame ? (currentFrame / maxFrame * 100) + '%' : '0%' }"></div>
          </div>
          <span class="frame-info">{{ currentFrame }} / {{ maxFrame }}</span>
          <button class="frame-btn" @click="nextFrame" title="下一帧">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M10 6L8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6z"/></svg>
          </button>
        </div>

        <!-- AI 建议 -->
        <div class="card ai-section">
          <div class="ai-header">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
            <span class="ai-title">AI 建议</span>
            <button class="btn-generate" @click="saveAndGenerate" :disabled="generating || !pairData">
              {{ generating ? '生成中...' : '生成建议' }}
            </button>
            <button class="btn-save" @click="saveText" :disabled="!finalText">保存</button>
          </div>
          <textarea
            class="ai-text"
            v-model="finalText"
            placeholder="点击「生成建议」，AI 将根据姿态差异与肌电数据自动生成改进建议..."
          ></textarea>
        </div>
      </main>

      <!-- 右侧标注面板 -->
      <aside class="side-panel">
        <!-- 卡片1: 样本信息 -->
        <div class="side-card info-card" @click.stop>
          <div class="info-row info-action">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg>
            <span>{{ pairData?.action_label || '等待加载' }}</span>
          </div>
          <div class="info-ab-columns">
            <!-- A 列 -->
            <div class="info-column">
              <div class="info-column-label"><span class="label-dot dot-a"></span>A</div>
              <!-- 日期选择 -->
              <div class="info-select-row" @click.stop>
                <button class="info-select-btn" @click="toggleDatePickerA">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
                  <span>{{ formatDate(getDateFromName(pairData?.sample_a?.name)) || '选择日期' }}</span>
                  <svg class="arrow-icon" width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg>
                </button>
                <div class="info-dropdown" v-if="showDatePickerA">
                  <div
                    v-for="d in datesForAction"
                    :key="d"
                    class="dropdown-option"
                    :class="{ active: d === getDateFromName(pairData?.sample_a?.name) }"
                    @click="selectDateForA(d)"
                  >{{ formatDate(d) }}</div>
                </div>
              </div>
              <!-- 完成序数选择 -->
              <div class="info-select-row" @click.stop>
                <button class="info-select-btn" @click="toggleOrdinalA">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
                  <span>第 {{ getOrdinalFromName(pairData?.sample_a?.name) || '--' }} 次</span>
                  <svg class="arrow-icon" width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg>
                </button>
                <div class="info-dropdown" v-if="showOrdinalA">
                  <div
                    v-for="ord in ordinalsForA"
                    :key="ord"
                    class="dropdown-option"
                    :class="{ active: String(ord) === getOrdinalFromName(pairData?.sample_a?.name) }"
                    @click="selectOrdinalForA(ord)"
                  >第 {{ ord }} 次</div>
                </div>
              </div>
            </div>
            <!-- B 列 -->
            <div class="info-column">
              <div class="info-column-label"><span class="label-dot dot-b"></span>B</div>
              <!-- 日期选择 -->
              <div class="info-select-row" @click.stop>
                <button class="info-select-btn" @click="toggleDatePickerB">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
                  <span>{{ formatDate(getDateFromName(pairData?.sample_b?.name)) || '选择日期' }}</span>
                  <svg class="arrow-icon" width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg>
                </button>
                <div class="info-dropdown" v-if="showDatePickerB">
                  <div
                    v-for="d in datesForAction"
                    :key="d"
                    class="dropdown-option"
                    :class="{ active: d === getDateFromName(pairData?.sample_b?.name) }"
                    @click="selectDateForB(d)"
                  >{{ formatDate(d) }}</div>
                </div>
              </div>
              <!-- 完成序数选择 -->
              <div class="info-select-row" @click.stop>
                <button class="info-select-btn" @click="toggleOrdinalB">
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
                  <span>第 {{ getOrdinalFromName(pairData?.sample_b?.name) || '--' }} 次</span>
                  <svg class="arrow-icon" width="10" height="10" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg>
                </button>
                <div class="info-dropdown" v-if="showOrdinalB">
                  <div
                    v-for="ord in ordinalsForB"
                    :key="ord"
                    class="dropdown-option"
                    :class="{ active: String(ord) === getOrdinalFromName(pairData?.sample_b?.name) }"
                    @click="selectOrdinalForB(ord)"
                  >第 {{ ord }} 次</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- 卡片2: 姿态差异 -->
        <div class="side-card diff-card">
          <div class="diff-card-header">
            <svg class="diff-icon" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="4" r="2.5"/><line x1="12" y1="6.5" x2="12" y2="14"/><line x1="12" y1="9" x2="7" y2="12"/><line x1="12" y1="9" x2="17" y2="12"/><line x1="12" y1="14" x2="8" y2="21"/><line x1="12" y1="14" x2="16" y2="21"/>
            </svg>
            <span>姿态差异</span>
          </div>
          <div class="diff-scroll-wrap">
            <!-- 悬浮上箭头 - 鼠标进入箭头热区才显示 -->
            <div class="scroll-arrow-hotzone hotzone-up">
              <div class="scroll-arrow arrow-up" @click.prevent="scrollPose(-1)" @mousedown.prevent>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 15.41L12 10.83l4.59 4.58L18 14l-6-6-6 6z"/></svg>
              </div>
            </div>
            <div class="diff-scroll" ref="poseScrollRef">
              <div v-if="regionGroups && Object.keys(regionGroups).length">
                <div v-for="(items, region) in regionGroups" :key="region" class="region-group">
                  <div class="region-label">{{ region }}</div>
                  <div v-for="(item, idx) in items" :key="idx" class="diff-item" :class="'sev-' + item.severity">
                    {{ item.description }}
                  </div>
                </div>
              </div>
              <div v-if="crossTags.length" class="cross-section">
                <div class="region-label">姿态-肌电关联</div>
                <div v-for="(tag, i) in crossTags" :key="'c'+i" class="cross-item" :class="crossType(tag)">
                  <span class="cross-dot">{{ crossIcon(tag) }}</span>
                  {{ tag }}
                </div>
              </div>
              <div v-if="!regionGroups || !Object.keys(regionGroups).length" class="empty-hint">
                {{ annotations?.structured ? '两个样本差异较小，无显著差异项' : '加载样本后自动生成' }}
              </div>
            </div>
            <!-- 悬浮下箭头 - 鼠标进入箭头热区才显示 -->
            <div class="scroll-arrow-hotzone hotzone-down">
              <div class="scroll-arrow arrow-down" @click.prevent="scrollPose(1)" @mousedown.prevent>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg>
              </div>
            </div>
          </div>
        </div>

        <!-- 卡片3: 肌电差异 -->
        <div class="side-card diff-card">
          <div class="diff-card-header">
            <svg class="diff-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#06b6d4" stroke-width="2"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
            <span>肌电差异</span>
          </div>
          <div class="diff-scroll-wrap">
            <!-- 悬浮上箭头 - 鼠标进入箭头热区才显示 -->
            <div class="scroll-arrow-hotzone hotzone-up">
              <div class="scroll-arrow arrow-up" @click.prevent="scrollEmg(-1)" @mousedown.prevent>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 15.41L12 10.83l4.59 4.58L18 14l-6-6-6 6z"/></svg>
              </div>
            </div>
            <div class="diff-scroll" ref="emgScrollRef">
              <div v-if="emgOnlyTags.length">
                <div v-for="(tag, i) in emgOnlyTags" :key="'e'+i" class="emg-item">{{ tag }}</div>
              </div>
              <div v-else class="empty-hint">加载样本后自动生成</div>
            </div>
            <!-- 悬浮下箭头 - 鼠标进入箭头热区才显示 -->
            <div class="scroll-arrow-hotzone hotzone-down">
              <div class="scroll-arrow arrow-down" @click.prevent="scrollEmg(1)" @mousedown.prevent>
                <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><path d="M7.41 8.59L12 13.17l4.59-4.58L18 10l-6 6-6-6z"/></svg>
              </div>
            </div>
          </div>
        </div>
      </aside>
    </div>

    <!-- 底部分页 -->
    <footer class="app-footer">
      <button class="page-btn" @click="changePage(currentPage - 1)" :disabled="currentPage <= 1">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M15.41 7.41L14 6l-6 6 6 6 1.41-1.41L10.83 12z"/></svg>
      </button>
      <button
        v-for="p in visiblePages"
        :key="p"
        class="page-btn"
        :class="{ active: p === currentPage }"
        @click="changePage(p)"
      >{{ p }}</button>
      <button class="page-btn" @click="changePage(currentPage + 1)" :disabled="currentPage >= actionIds.length">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M10 6L8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6z"/></svg>
      </button>
    </footer>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, nextTick, watch, onBeforeUnmount } from 'vue'
import { getPair, getInitialAnnotations, generateDescription, getDatasetInfo, getActionsForDate, getDatesForAction, findSample, getOrdinalsForDateAction } from './api'
import SkeletonViewer from './components/SkeletonViewer.vue'
import EmgChart from './components/EmgChart.vue'

const pairData = ref(null)
const annotations = ref(null)
const finalText = ref('')
const generating = ref(false)

const selectedAction = ref('')
const actionIds = ref([])
const currentPage = ref(1)
const currentFrame = ref(0)
const frameA = ref(0)
const frameB = ref(0)
const playingA = ref(false)
const playingB = ref(false)
const syncPlaying = ref(false)
const emgLegendSelected = ref(null)
let syncTimer = null

const maxFrame = computed(() => {
  if (!pairData.value) return 0
  const a = pairData.value.sample_a?.skeleton?.num_frames || 0
  const b = pairData.value.sample_b?.skeleton?.num_frames || 0
  return Math.max(Math.min(a, b) - 1, 0)
})

const visiblePages = computed(() => {
  const total = actionIds.value.length
  if (!total) return []
  const pages = []
  const start = Math.max(1, currentPage.value - 2)
  const end = Math.min(total, start + 4)
  for (let i = start; i <= end; i++) pages.push(i)
  return pages
})

// ---- 结构化标注数据 ----

const regionGroups = computed(() => {
  const s = annotations.value?.structured
  if (!s || !s.aggregated_differences) return null
  const groups = {}
  const regionOrder = ['头颈', '躯干', '上肢', '下肢', '全身']
  const regionMap = {
    '头部': '头颈', '头颈': '头颈', '颈部': '头颈',
    '躯干': '躯干', '躯干中心': '躯干', '双肩': '躯干',
    '双臂': '上肢', '双肘': '上肢', '双手': '上肢', '上肢': '上肢',
    '左肩': '上肢', '左臂': '上肢', '左肘': '上肢', '左手': '上肢',
    '右肩': '上肢', '右臂': '上肢', '右肘': '上肢', '右手': '上肢',
    '双腿': '下肢', '双膝': '下肢', '双脚': '下肢', '下肢': '下肢',
    '左腿': '下肢', '左膝': '下肢', '左脚': '下肢', '左踝': '下肢',
    '右腿': '下肢', '右膝': '下肢', '右脚': '下肢', '右踝': '下肢',
    '全身': '全身',
  }
  // 先尝试只保留非 mild 差异
  for (const diff of s.aggregated_differences) {
    if (diff.severity === 'mild') continue
    const region = regionMap[diff.body_part] || '全身'
    if (!groups[region]) groups[region] = []
    groups[region].push(diff)
  }
  // 如果全是 mild，则显示全部
  if (!Object.keys(groups).length && s.aggregated_differences.length) {
    for (const diff of s.aggregated_differences) {
      const region = regionMap[diff.body_part] || '全身'
      if (!groups[region]) groups[region] = []
      groups[region].push(diff)
    }
  }
  const ordered = {}
  for (const r of regionOrder) {
    if (groups[r]) ordered[r] = groups[r]
  }
  return ordered
})

const emgOnlyTags = computed(() => {
  if (!annotations.value) return []
  return (annotations.value.emg_tags || []).filter(t =>
    !t.includes('一致') && !t.includes('代偿') && !t.includes('效率')
  )
})

const crossTags = computed(() => {
  if (!annotations.value) return []
  return (annotations.value.emg_tags || []).filter(t =>
    t.includes('一致') || t.includes('代偿') || t.includes('效率')
  )
})

function crossType(tag) {
  if (tag.includes('协调')) return 'cross-ok'
  if (tag.includes('代偿')) return 'cross-warn'
  if (tag.includes('效率')) return 'cross-low'
  return ''
}

function crossIcon(tag) {
  if (tag.includes('协调')) return '\u2713'
  if (tag.includes('代偿')) return '!'
  if (tag.includes('效率')) return '\u25BC'
  return '\u25CF'
}

// ---- 右侧卡片滚动控制（拖拽 + 箭头 + 触底反弹） ----

const poseScrollRef = ref(null)
const emgScrollRef = ref(null)
const poseCanScrollUp = ref(false)
const poseCanScrollDown = ref(false)
const emgCanScrollUp = ref(false)
const emgCanScrollDown = ref(false)

function updateScrollState(el, canUp, canDown) {
  if (!el) return
  canUp.value = el.scrollTop > 0
  canDown.value = el.scrollTop + el.clientHeight < el.scrollHeight - 2
}

function bounceEl(el, dir) {
  el.style.transition = 'transform 0.12s ease-out'
  el.style.transform = `translateY(${dir < 0 ? 8 : -8}px)`
  setTimeout(() => {
    el.style.transition = 'transform 0.25s cubic-bezier(0.34,1.56,0.64,1)'
    el.style.transform = 'translateY(0)'
  }, 120)
}

function scrollByItem(el, dir, canUp, canDown) {
  if (!el) return
  const items = el.querySelectorAll('.diff-item, .emg-item, .cross-item')
  if (!items.length) return
  const itemH = items[0].offsetHeight + 4
  const maxScroll = el.scrollHeight - el.clientHeight
  if ((dir < 0 && el.scrollTop <= 0) || (dir > 0 && el.scrollTop >= maxScroll)) {
    bounceEl(el, dir)
    return
  }
  const target = el.scrollTop + dir * itemH
  el.scrollTo({ top: Math.max(0, Math.min(target, maxScroll)), behavior: 'smooth' })
  setTimeout(() => updateScrollState(el, canUp, canDown), 300)
}

function scrollPose(dir) {
  scrollByItem(poseScrollRef.value, dir, poseCanScrollUp, poseCanScrollDown)
}
function scrollEmg(dir) {
  scrollByItem(emgScrollRef.value, dir, emgCanScrollUp, emgCanScrollDown)
}

// 鼠标拖拽滚动
function setupDragScroll(el, canUp, canDown) {
  if (!el) return
  let isDragging = false
  let startY = 0
  let startScroll = 0

  const onMouseDown = (e) => {
    // 忽略点击在原生滚动条上
    if (e.offsetX > el.clientWidth) return
    isDragging = true
    startY = e.clientY
    startScroll = el.scrollTop
    el.style.userSelect = 'none'
    e.preventDefault()
  }
  const onMouseMove = (e) => {
    if (!isDragging) return
    const dy = startY - e.clientY
    el.scrollTop = startScroll + dy
  }
  const onMouseUp = () => {
    if (!isDragging) return
    isDragging = false
    el.style.userSelect = ''
    updateScrollState(el, canUp, canDown)
    // 触底/触顶反弹
    const maxScroll = el.scrollHeight - el.clientHeight
    if (el.scrollTop <= 0) bounceEl(el, -1)
    else if (el.scrollTop >= maxScroll && maxScroll > 0) bounceEl(el, 1)
  }

  el.addEventListener('mousedown', onMouseDown)
  document.addEventListener('mousemove', onMouseMove)
  document.addEventListener('mouseup', onMouseUp)

  // 滚轮触底反弹
  el.addEventListener('wheel', (e) => {
    const maxScroll = el.scrollHeight - el.clientHeight
    if (maxScroll <= 0) return
    setTimeout(() => {
      updateScrollState(el, canUp, canDown)
      if ((e.deltaY < 0 && el.scrollTop <= 0) || (e.deltaY > 0 && el.scrollTop >= maxScroll)) {
        bounceEl(el, e.deltaY > 0 ? 1 : -1)
      }
    }, 50)
  }, { passive: true })

  // native scroll event
  el.addEventListener('scroll', () => updateScrollState(el, canUp, canDown), { passive: true })

  return () => {
    el.removeEventListener('mousedown', onMouseDown)
    document.removeEventListener('mousemove', onMouseMove)
    document.removeEventListener('mouseup', onMouseUp)
  }
}

let cleanupPose = null
let cleanupEmg = null

watch(annotations, () => {
  nextTick(() => {
    updateScrollState(poseScrollRef.value, poseCanScrollUp, poseCanScrollDown)
    updateScrollState(emgScrollRef.value, emgCanScrollUp, emgCanScrollDown)
    if (!cleanupPose && poseScrollRef.value) cleanupPose = setupDragScroll(poseScrollRef.value, poseCanScrollUp, poseCanScrollDown)
    if (!cleanupEmg && emgScrollRef.value) cleanupEmg = setupDragScroll(emgScrollRef.value, emgCanScrollUp, emgCanScrollDown)
  })
})

onBeforeUnmount(() => {
  if (cleanupPose) cleanupPose()
  if (cleanupEmg) cleanupEmg()
})

// ---- 数据加载 ----

async function loadPair(page) {
  annotations.value = null
  finalText.value = ''
  currentFrame.value = 0
  frameA.value = 0
  frameB.value = 0
  playingA.value = false
  playingB.value = false
  syncPlaying.value = false
  clearInterval(syncTimer)
  syncTimer = null
  try {
    const { data } = await getPair(page - 1, 'cross_date', selectedAction.value)
    pairData.value = data
    loadAnnotations()
  } catch (e) {
    console.error('加载样本对失败:', e)
  }
}

async function loadAnnotations() {
  if (!pairData.value) return
  try {
    const { data } = await getInitialAnnotations(
      pairData.value.sample_a.index,
      pairData.value.sample_b.index,
    )
    annotations.value = data
  } catch (e) {
    console.error('获取标注失败:', e)
  }
}

async function saveAndGenerate() {
  if (!pairData.value) return
  generating.value = true
  try {
    const { data } = await generateDescription(
      pairData.value.sample_a.index,
      pairData.value.sample_b.index,
      annotations.value,
    )
    finalText.value = data.text
  } catch (e) {
    console.error('生成失败:', e)
  } finally {
    generating.value = false
  }
}

function saveText() {
  alert('标注文本已保存！')
}

function changePage(p) {
  const total = actionIds.value.length
  if (p < 1 || p > total) return
  currentPage.value = p
  const aid = actionIds.value[p - 1]
  if (selectedAction.value !== aid) {
    selectedAction.value = aid
    loadPair(1)
  }
}

function prevFrame() {
  if (currentFrame.value > 0) {
    currentFrame.value--
    frameA.value = currentFrame.value
    frameB.value = currentFrame.value
  }
}
function nextFrame() {
  if (currentFrame.value < maxFrame.value) {
    currentFrame.value++
    frameA.value = currentFrame.value
    frameB.value = currentFrame.value
  }
}

// 滑块手动拖动时同步 A/B
watch(currentFrame, (v) => {
  // 只在非播放状态（手动拖拽滑块）时同步两侧
  if (!playingA.value && !playingB.value && !syncPlaying.value) {
    frameA.value = v
    frameB.value = v
  }
})

function startFrameTimer() {
  if (syncTimer) return
  syncTimer = setInterval(() => {
    if (syncPlaying.value) {
      // 同步模式：两侧一起走
      if (currentFrame.value >= maxFrame.value) {
        stopAllPlay()
      } else {
        currentFrame.value++
        frameA.value = currentFrame.value
        frameB.value = currentFrame.value
      }
    } else if (playingA.value) {
      // 仅 A 播放
      if (frameA.value >= maxFrame.value) {
        playingA.value = false
        stopFrameTimer()
      } else {
        frameA.value++
        currentFrame.value = frameA.value
      }
    } else if (playingB.value) {
      // 仅 B 播放
      if (frameB.value >= maxFrame.value) {
        playingB.value = false
        stopFrameTimer()
      } else {
        frameB.value++
        currentFrame.value = frameB.value
      }
    }
  }, 80)
}

function stopFrameTimer() {
  clearInterval(syncTimer)
  syncTimer = null
}

function stopAllPlay() {
  playingA.value = false
  playingB.value = false
  syncPlaying.value = false
  stopFrameTimer()
}

function togglePlayA() {
  if (playingA.value) {
    playingA.value = false
    if (!playingB.value) stopFrameTimer()
    return
  }
  // 开始播放 A，停止 B 和同步
  playingB.value = false
  syncPlaying.value = false
  stopFrameTimer()
  playingA.value = true
  startFrameTimer()
}

function togglePlayB() {
  if (playingB.value) {
    playingB.value = false
    if (!playingA.value) stopFrameTimer()
    return
  }
  // 开始播放 B，停止 A 和同步
  playingA.value = false
  syncPlaying.value = false
  stopFrameTimer()
  playingB.value = true
  startFrameTimer()
}

function toggleSyncPlay() {
  if (syncPlaying.value) {
    stopAllPlay()
    return
  }
  // 同步播放前对齐两侧帧
  playingA.value = false
  playingB.value = false
  stopFrameTimer()
  frameA.value = currentFrame.value
  frameB.value = currentFrame.value
  syncPlaying.value = true
  startFrameTimer()
}

function parseName(name) {
  if (!name) return ''
  const parts = name.split('-')
  return `${parts[0]} | ID:${parts[1]} | #${parts[3]}`
}

// ---- 动作下拉 & 日期选择器 & 序数选择器 ----
const showDatePickerA = ref(false)
const showDatePickerB = ref(false)
const datesForAction = ref([])
const showOrdinalA = ref(false)
const showOrdinalB = ref(false)
const ordinalsForA = ref([])
const ordinalsForB = ref([])

function getDateFromName(name) {
  if (!name) return ''
  return name.split('-')[0]
}

function getActionIdFromName(name) {
  if (!name) return ''
  return name.split('-')[1]
}

function getOrdinalFromName(name) {
  if (!name) return ''
  return name.split('-')[3]
}

function formatDate(dateStr) {
  if (!dateStr || dateStr.length !== 4) return dateStr
  return dateStr.slice(0, 2) + '月' + dateStr.slice(2) + '日'
}

async function toggleDatePickerA() {
  showDatePickerB.value = false
  if (showDatePickerA.value) {
    showDatePickerA.value = false
    return
  }
  const actionId = getActionIdFromName(pairData.value?.sample_a?.name)
  if (!actionId) return
  try {
    const { data } = await getDatesForAction(actionId)
    datesForAction.value = data.dates || []
  } catch (e) { console.error(e) }
  showDatePickerA.value = true
}

async function toggleDatePickerB() {
  showDatePickerA.value = false
  if (showDatePickerB.value) {
    showDatePickerB.value = false
    return
  }
  const actionId = getActionIdFromName(pairData.value?.sample_b?.name)
  if (!actionId) return
  try {
    const { data } = await getDatesForAction(actionId)
    datesForAction.value = data.dates || []
  } catch (e) { console.error(e) }
  showDatePickerB.value = true
}

async function selectDateForA(newDate) {
  showDatePickerA.value = false
  if (!pairData.value) return
  const actionId = getActionIdFromName(pairData.value.sample_a.name)
  try {
    const { data } = await findSample(newDate, actionId)
    pairData.value.sample_a = data
    currentFrame.value = 0
    frameA.value = 0
    stopAllPlay()
    loadAnnotations()
  } catch (e) {
    console.error('切换日期失败:', e)
  }
}

async function selectDateForB(newDate) {
  showDatePickerB.value = false
  if (!pairData.value) return
  const actionId = getActionIdFromName(pairData.value.sample_b.name)
  try {
    const { data } = await findSample(newDate, actionId)
    pairData.value.sample_b = data
    currentFrame.value = 0
    frameB.value = 0
    stopAllPlay()
    loadAnnotations()
  } catch (e) {
    console.error('切换日期失败:', e)
  }
}

function closeAllDropdowns() {
  showDatePickerA.value = false
  showDatePickerB.value = false
  showOrdinalA.value = false
  showOrdinalB.value = false
}

async function toggleOrdinalA() {
  showDatePickerA.value = false
  showDatePickerB.value = false
  showOrdinalB.value = false
  if (showOrdinalA.value) {
    showOrdinalA.value = false
    return
  }
  const date = getDateFromName(pairData.value?.sample_a?.name)
  const actionId = getActionIdFromName(pairData.value?.sample_a?.name)
  if (!date || !actionId) return
  try {
    const { data } = await getOrdinalsForDateAction(date, actionId)
    ordinalsForA.value = data.ordinals || []
  } catch (e) { console.error(e) }
  showOrdinalA.value = true
}

async function toggleOrdinalB() {
  showDatePickerA.value = false
  showDatePickerB.value = false
  showOrdinalA.value = false
  if (showOrdinalB.value) {
    showOrdinalB.value = false
    return
  }
  const date = getDateFromName(pairData.value?.sample_b?.name)
  const actionId = getActionIdFromName(pairData.value?.sample_b?.name)
  if (!date || !actionId) return
  try {
    const { data } = await getOrdinalsForDateAction(date, actionId)
    ordinalsForB.value = data.ordinals || []
  } catch (e) { console.error(e) }
  showOrdinalB.value = true
}

async function selectOrdinalForA(newOrdinal) {
  showOrdinalA.value = false
  if (!pairData.value) return
  const dateA = getDateFromName(pairData.value.sample_a.name)
  const actionId = getActionIdFromName(pairData.value.sample_a.name)
  try {
    const { data } = await findSample(dateA, actionId, newOrdinal)
    pairData.value.sample_a = data
    currentFrame.value = 0
    frameA.value = 0
    stopAllPlay()
    loadAnnotations()
  } catch (e) {
    console.error('切换序数失败:', e)
  }
}

async function selectOrdinalForB(newOrdinal) {
  showOrdinalB.value = false
  if (!pairData.value) return
  const dateB = getDateFromName(pairData.value.sample_b.name)
  const actionId = getActionIdFromName(pairData.value.sample_b.name)
  try {
    const { data } = await findSample(dateB, actionId, newOrdinal)
    pairData.value.sample_b = data
    currentFrame.value = 0
    frameB.value = 0
    stopAllPlay()
    loadAnnotations()
  } catch (e) {
    console.error('切换序数失败:', e)
  }
}

async function selectAction(aid) {
  if (selectedAction.value === aid) return
  selectedAction.value = aid
  // 同步页码
  const idx = actionIds.value.indexOf(aid)
  if (idx >= 0) currentPage.value = idx + 1
  loadPair(1)
}

onMounted(async () => {
  try {
    const { data } = await getDatasetInfo()
    actionIds.value = data.action_ids || []
    // 默认选中第一个动作
    if (actionIds.value.length) {
      selectedAction.value = actionIds.value[0]
      currentPage.value = 1
    }
  } catch (e) {
    console.error('获取数据集信息失败:', e)
  }
  loadPair(1)
})
</script>

<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { margin: 0; padding: 0; box-sizing: border-box; }
body {
  font-family: 'Inter', 'Microsoft YaHei', 'PingFang SC', system-ui, sans-serif;
  background: #f0f4f8;
  color: #1e293b;
}

.app { display: flex; flex-direction: column; height: 100vh; }

/* ======== Header ======== */
.app-header {
  background: #fff;
  border-bottom: 1px solid #e2e8f0;
  padding: 10px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
.header-left { display: flex; align-items: center; gap: 10px; }
.logo-icon { flex-shrink: 0; }
.app-header h1 {
  font-size: 18px;
  font-weight: 700;
  color: #1e40af;
}
/* ======== Body ======== */
.app-body { flex: 1; display: flex; overflow: hidden; }

/* ======== Left Nav ======== */
.action-panel {
  width: 130px;
  background: #fff;
  border-right: 1px solid #e2e8f0;
  display: flex;
  flex-direction: column;
  overflow-y: auto;
}
.nav-title {
  font-size: 14px;
  font-weight: 700;
  color: #2563eb;
  text-transform: uppercase;
  letter-spacing: 1px;
  padding: 14px 12px 10px;
  border-bottom: 1px solid #f1f5f9;
  text-align: center;
}
.action-list { display: flex; flex-direction: column; overflow-y: auto; }
.action-item {
  padding: 14px 12px;
  border: none;
  background: transparent;
  text-align: center;
  font-size: 15px;
  color: #64748b;
  cursor: pointer;
  border-left: 3px solid transparent;
  transition: all 0.12s;
}
.action-item:hover { background: #f1f5f9; color: #1e293b; }
.action-item.active {
  background: #eff6ff;
  color: #2563eb;
  border-left-color: #2563eb;
  font-weight: 600;
}

/* ======== Main ======== */
.main-panel {
  flex: 1;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow: hidden;
  background: #f0f4f8;
}

.card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 10px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

.pose-row, .emg-row { display: flex; gap: 10px; }
.pose-row { flex: 5; min-height: 0; }
.emg-row { flex: 3; min-height: 0; }
.pose-box { flex: 1; min-height: 0; display: flex; flex-direction: column; }
.emg-box { flex: 1; min-height: 0; display: flex; flex-direction: column; }

.card-label {
  font-size: 13px;
  font-weight: 600;
  color: #475569;
  margin-bottom: 4px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.label-dot { width: 8px; height: 8px; border-radius: 50%; }
.dot-a { background: #2563eb; }
.dot-b { background: #7c3aed; }
.sample-info { font-size: 11px; font-weight: 400; color: #94a3b8; }

.play-btn-inline {
  margin-left: auto;
  width: 26px; height: 26px;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  background: #fff;
  color: #64748b;
  font-size: 12px;
  cursor: pointer;
  display: flex; align-items: center; justify-content: center;
  transition: all 0.12s;
}
.play-btn-inline:hover { border-color: #2563eb; color: #2563eb; }

/* ======== Frame Control ======== */
.frame-control {
  display: flex; align-items: center; gap: 10px; padding: 8px 12px;
  flex-shrink: 0;
}
.frame-btn {
  width: 30px; height: 30px;
  border: 1px solid #e2e8f0; background: #fff; border-radius: 6px;
  cursor: pointer; color: #64748b;
  display: flex; align-items: center; justify-content: center;
  transition: all 0.12s;
}
.frame-btn:hover { border-color: #2563eb; color: #2563eb; }
.sync-play-btn {
  display: flex; align-items: center; justify-content: center; gap: 5px;
  width: 100px; padding: 5px 0; border: none;
  background: #2563eb; color: #fff;
  border-radius: 6px; cursor: pointer;
  font-size: 13px; font-weight: 600;
  white-space: nowrap; transition: background 0.15s;
}
.sync-play-btn:hover { background: #1d4ed8; }
.pause-text { letter-spacing: 0.5em; margin-left: 0.25em; }

.slider-wrap {
  flex: 1; position: relative; height: 6px;
  border-radius: 3px; background: #e2e8f0;
}
.slider-progress {
  position: absolute; left: 0; top: 0; height: 100%;
  border-radius: 3px; background: #2563eb;
  pointer-events: none; transition: width 0.05s linear;
}
.frame-slider {
  position: absolute; left: 0; top: -6px; width: 100%; height: 18px;
  -webkit-appearance: none; appearance: none;
  background: transparent; cursor: pointer; z-index: 2;
}
.frame-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  width: 14px; height: 14px; border-radius: 50%;
  background: #2563eb; border: 2px solid #fff;
  box-shadow: 0 0 4px rgba(37,99,235,0.4);
}
.frame-slider::-moz-range-thumb {
  width: 14px; height: 14px; border-radius: 50%;
  background: #2563eb; border: 2px solid #fff;
  box-shadow: 0 0 4px rgba(37,99,235,0.4);
}
.frame-info {
  font-size: 12px; color: #94a3b8; white-space: nowrap;
  min-width: 65px; text-align: center; font-variant-numeric: tabular-nums;
}

/* ======== AI 建议 ======== */
.ai-section { padding: 10px 14px; flex: 2; min-height: 0; display: flex; flex-direction: column; }
.ai-header {
  display: flex; align-items: center; gap: 8px; margin-bottom: 8px; flex-shrink: 0;
}
.ai-title { font-size: 14px; font-weight: 600; color: #1e293b; }
.btn-generate {
  margin-left: auto;
  padding: 5px 14px; border: none;
  background: #2563eb; color: #fff;
  border-radius: 6px; font-size: 12px; font-weight: 600;
  cursor: pointer; transition: background 0.15s;
}
.btn-generate:hover:not(:disabled) { background: #1d4ed8; }
.btn-generate:disabled { opacity: 0.4; cursor: not-allowed; }
.btn-save {
  padding: 5px 12px; background: #fff; color: #64748b;
  border: 1px solid #e2e8f0; border-radius: 6px;
  font-size: 12px; font-weight: 500; cursor: pointer;
  transition: all 0.12s;
}
.btn-save:hover:not(:disabled) { border-color: #2563eb; color: #2563eb; }
.btn-save:disabled { opacity: 0.3; cursor: not-allowed; }

.ai-text {
  width: 100%; border: 1px solid #e2e8f0; border-radius: 8px;
  padding: 8px 10px; font-size: 15px; line-height: 1.8;
  resize: none; font-family: inherit;
  background: #f8fafc; color: #1e293b;
  flex: 1; min-height: 0;
}
.ai-text::placeholder { color: #94a3b8; }
.ai-text:focus { outline: none; border-color: #93c5fd; box-shadow: 0 0 0 3px rgba(37,99,235,0.08); }

/* ======== Right Side Panel ======== */
.side-panel {
  width: 360px;
  background: #f0f4f8;
  border-left: 1px solid #e2e8f0;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 8px;
  overflow: hidden;
}

.side-card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

/* -- 卡片1: 样本信息 -- */
.info-card {
  padding: 10px 14px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  flex-shrink: 0;
}
.info-row {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 14px;
  color: #334155;
}
.info-action {
  font-size: 17px;
  font-weight: 700;
  color: #1e40af;
}
.info-ab-columns {
  display: flex;
  flex-direction: row;
  gap: 8px;
}
.info-column {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}
.info-column-label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 600;
  color: #334155;
}
.info-select-row {
  position: relative;
}
.info-select-btn {
  display: flex;
  align-items: center;
  gap: 5px;
  width: 100%;
  padding: 5px 8px;
  border: 1px solid #e2e8f0;
  border-radius: 6px;
  background: #f8fafc;
  font-size: 12px;
  color: #334155;
  cursor: pointer;
  transition: border-color 0.15s;
}
.info-select-btn:hover {
  border-color: #93c5fd;
}
.info-select-btn .arrow-icon {
  margin-left: auto;
  flex-shrink: 0;
}
.info-dropdown {
  position: absolute;
  top: 100%;
  left: 0;
  right: 0;
  z-index: 100;
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  box-shadow: 0 4px 12px rgba(0,0,0,0.1);
  max-height: 180px;
  overflow-y: auto;
  margin-top: 2px;
}

/* -- 动作下拉选择器 -- */

.dropdown-option {
  font-size: 13px;
  color: #334155;
  padding: 6px 10px;
  border-radius: 5px;
  cursor: pointer;
  transition: all 0.1s;
}
.dropdown-option:hover { background: #eff6ff; color: #2563eb; }
.dropdown-option.active { background: #2563eb; color: #fff; font-weight: 600; }

/* -- 卡片2/3: 差异卡片 -- */
.diff-card {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
  position: relative;
  overflow: hidden;
  justify-content: flex-start;
}
.diff-card-header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 14px 5px;
  font-size: 16px;
  font-weight: 700;
  color: #1e293b;
  flex-shrink: 0;
  border-bottom: 1px solid #f1f5f9;
}
.diff-icon { flex-shrink: 0; }

/* -- 滚动容器包裹层 -- */
.diff-scroll-wrap {
  flex: 1;
  position: relative;
  min-height: 0;
  overflow: hidden;
}

.diff-scroll {
  height: 100%;
  overflow-y: auto;
  padding: 6px 18px 10px;
  scroll-behavior: smooth;
}
.diff-scroll::-webkit-scrollbar { width: 5px; }
.diff-scroll::-webkit-scrollbar-track { background: transparent; }
.diff-scroll::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
.diff-scroll::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

/* -- 箭头热区（透明感应区，鼠标进入时显示箭头） -- */
.scroll-arrow-hotzone {
  position: absolute;
  left: 0;
  right: 0;
  height: 52px;
  z-index: 4;
}
.hotzone-up { top: 0; }
.hotzone-down { bottom: 0; }

/* -- 悬浮渐变箭头（不占空间） -- */
.scroll-arrow {
  position: absolute;
  left: 0;
  right: 0;
  height: 34px;
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: default;
  color: #94a3b8;
  z-index: 3;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.2s, color 0.15s;
}
.scroll-arrow-hotzone:hover .scroll-arrow {
  opacity: 1;
  pointer-events: auto;
}
.scroll-arrow:hover { color: #2563eb; }

.arrow-up {
  top: 0;
  background: linear-gradient(to bottom, rgba(255,255,255,0.92) 40%, rgba(255,255,255,0));
}
.arrow-down {
  bottom: 0;
  background: linear-gradient(to top, rgba(255,255,255,0.92) 40%, rgba(255,255,255,0));
  border-radius: 0 0 12px 12px;
}

.region-group { margin-bottom: 8px; }
.region-label {
  font-size: 12px; font-weight: 600; color: #2563eb;
  text-transform: uppercase; letter-spacing: 0.5px;
  margin-bottom: 4px;
  margin-top: 2px;
}
.diff-item {
  font-size: 13px; color: #334155; line-height: 1.6;
  padding: 7px 12px; margin-bottom: 4px;
  border-left: 3px solid #93c5fd;
  border-radius: 0 6px 6px 0;
  background: #f8fafc;
}
.diff-item.sev-significant { border-left-color: #ef4444; background: #fef2f2; }
.diff-item.sev-moderate { border-left-color: #f59e0b; background: #fffbeb; }

.empty-hint {
  font-size: 13px; color: #94a3b8; text-align: center; padding: 20px 0;
}

.cross-section { margin-top: 10px; }
.cross-item {
  display: flex; align-items: flex-start; gap: 8px;
  font-size: 13px; padding: 7px 10px; border-radius: 6px;
  margin-bottom: 4px; line-height: 1.6;
}
.cross-dot {
  flex-shrink: 0; width: 18px; height: 18px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; font-weight: 700; margin-top: 1px;
}
.cross-ok { background: #f0fdf4; color: #166534; }
.cross-ok .cross-dot { background: #bbf7d0; color: #15803d; }
.cross-warn { background: #fffbeb; color: #92400e; }
.cross-warn .cross-dot { background: #fde68a; color: #b45309; }
.cross-low { background: #fef2f2; color: #991b1b; }
.cross-low .cross-dot { background: #fecaca; color: #dc2626; }

.emg-item {
  font-size: 13px; color: #334155; padding: 7px 12px;
  margin-bottom: 4px; border-radius: 6px; background: #f8fafc;
  border-left: 3px solid #06b6d4;
  line-height: 1.6;
}

/* ======== Footer ======== */
.app-footer {
  background: #fff; border-top: 1px solid #e2e8f0;
  padding: 8px; display: flex; justify-content: center; gap: 4px;
}
.page-btn {
  min-width: 32px; height: 28px;
  border: 1px solid #e2e8f0; background: #fff; color: #64748b;
  border-radius: 6px; cursor: pointer; font-size: 13px;
  display: flex; align-items: center; justify-content: center;
  transition: all 0.12s;
}
.page-btn:hover:not(:disabled) { border-color: #2563eb; color: #2563eb; }
.page-btn.active { background: #2563eb; color: #fff; border-color: #2563eb; }
.page-btn:disabled { opacity: 0.3; cursor: not-allowed; }

/* ======== Scrollbar ======== */
.action-list::-webkit-scrollbar { width: 4px; }
.action-list::-webkit-scrollbar-track { background: transparent; }
.action-list::-webkit-scrollbar-thumb { background: #e2e8f0; border-radius: 2px; }
</style>
