<template>
  <div ref="containerRef" class="skeleton-container"></div>
</template>

<script setup>
/**
 * 3D 骨架可视化组件
 * 坐标变换复用 visualiseNPZ.py 的逻辑：
 * NTU 原始: X=左右, Y=上下, Z=前后
 * 可视化:   x=Z(前后), y=X(左右), z=Y(上下)
 */
import { ref, watch, onMounted, onBeforeUnmount } from 'vue'
import * as THREE from 'three'

const props = defineProps({
  frames: { type: Array, default: null },    // (T, 25, 3)
  playing: { type: Boolean, default: false },
  currentFrame: { type: Number, default: 0 },
})

const emit = defineEmits(['ended'])

// NTU 骨架连接
const EDGES = [
  [0,1],[1,20],[20,2],[2,3],
  [20,4],[4,5],[5,6],[6,7],[7,21],[7,22],
  [20,8],[8,9],[9,10],[10,11],[11,23],[11,24],
  [0,12],[12,13],[13,14],[14,15],
  [0,16],[16,17],[17,18],[18,19],
]

const containerRef = ref(null)
let scene, camera, renderer, jointGroup, lineGroup
let localFrame = 0

function initScene() {
  const el = containerRef.value
  if (!el) return
  const w = el.clientWidth
  const h = el.clientHeight

  scene = new THREE.Scene()
  scene.background = new THREE.Color(0xf8fafc)

  camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 100)
  camera.position.set(3, 1, 3)
  camera.lookAt(0, 0.8, 0)

  renderer = new THREE.WebGLRenderer({ antialias: true })
  renderer.setSize(w, h)
  renderer.setPixelRatio(window.devicePixelRatio)
  el.appendChild(renderer.domElement)

  // 灯光
  scene.add(new THREE.AmbientLight(0xffffff, 0.7))
  const dir = new THREE.DirectionalLight(0xffffff, 0.5)
  dir.position.set(5, 5, 5)
  scene.add(dir)

  // 地面网格
  const grid = new THREE.GridHelper(4, 10, 0xd0d5dd, 0xe8ecf0)
  scene.add(grid)

  // 关节点组
  jointGroup = new THREE.Group()
  scene.add(jointGroup)
  for (let i = 0; i < 25; i++) {
    const geo = new THREE.SphereGeometry(0.03, 8, 8)
    const mat = new THREE.MeshPhongMaterial({ color: 0x2563eb, emissive: 0x2563eb, emissiveIntensity: 0.15 })
    const sphere = new THREE.Mesh(geo, mat)
    jointGroup.add(sphere)
  }

  // 骨架线段组
  lineGroup = new THREE.Group()
  scene.add(lineGroup)
  for (let i = 0; i < EDGES.length; i++) {
    const geo = new THREE.BufferGeometry()
    const positions = new Float32Array(6)
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    const mat = new THREE.LineBasicMaterial({ color: 0x3b82f6, linewidth: 2 })
    lineGroup.add(new THREE.Line(geo, mat))
  }

  renderer.render(scene, camera)
}

function updateFrame(frameIdx) {
  if (!props.frames || !jointGroup) return
  const idx = Math.min(frameIdx, props.frames.length - 1)
  if (idx < 0) return
  const joints = props.frames[idx] // (25, 3)

  // 坐标变换: x=Z, y=X, z=Y (同 visualiseNPZ.py)
  for (let i = 0; i < 25; i++) {
    const [origX, origY, origZ] = joints[i]
    jointGroup.children[i].position.set(origZ, origY, origX)
  }

  // 更新骨架线段
  for (let e = 0; e < EDGES.length; e++) {
    const [a, b] = EDGES[e]
    const pa = jointGroup.children[a].position
    const pb = jointGroup.children[b].position
    const posArr = lineGroup.children[e].geometry.attributes.position.array
    posArr[0] = pa.x; posArr[1] = pa.y; posArr[2] = pa.z
    posArr[3] = pb.x; posArr[4] = pb.y; posArr[5] = pb.z
    lineGroup.children[e].geometry.attributes.position.needsUpdate = true
  }

  renderer.render(scene, camera)
}

// 播放动画
let playTimer = null
watch(() => props.playing, (val) => {
  if (val) {
    localFrame = props.currentFrame
    playTimer = setInterval(() => {
      if (!props.frames) return
      localFrame = localFrame + 1
      if (localFrame >= props.frames.length) {
        localFrame = props.frames.length - 1
        clearInterval(playTimer)
        playTimer = null
        emit('ended')
        return
      }
      updateFrame(localFrame)
    }, 80)
  } else {
    clearInterval(playTimer)
    playTimer = null
  }
})

watch(() => props.currentFrame, (f) => {
  if (!props.playing) updateFrame(f)
})

watch(() => props.frames, () => {
  updateFrame(props.currentFrame)
}, { deep: false })

onMounted(() => {
  initScene()
  // 监听容器大小变化
  const ro = new ResizeObserver(() => {
    if (!containerRef.value || !renderer) return
    const w = containerRef.value.clientWidth
    const h = containerRef.value.clientHeight
    camera.aspect = w / h
    camera.updateProjectionMatrix()
    renderer.setSize(w, h)
    renderer.render(scene, camera)
  })
  ro.observe(containerRef.value)
})

onBeforeUnmount(() => {
  clearInterval(playTimer)
  if (renderer) renderer.dispose()
})
</script>

<style scoped>
.skeleton-container {
  width: 100%;
  height: calc(100% - 28px);
}
</style>
