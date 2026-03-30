import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 60000,
})

/** 获取数据集信息 */
export function getDatasetInfo(actionId = '') {
  return api.get('/dataset/info', { params: { action_id: actionId } })
}

/** 按页获取一对样本 */
export function getPair(page, mode = 'cross_date', actionId = '') {
  return api.get('/pair', { params: { page, mode, action_id: actionId } })
}

/** 获取初始差异标注 */
export function getInitialAnnotations(indexA, indexB) {
  return api.post('/annotate/initial', {
    index_a: indexA,
    index_b: indexB,
  })
}

/** 生成最终描述文本 */
export function generateDescription(indexA, indexB, annotations = null) {
  return api.post('/annotate/generate', {
    index_a: indexA,
    index_b: indexB,
    initial_annotations: annotations,
  })
}

/** 获取某日期下所有可用的动作 ID */
export function getActionsForDate(date) {
  return api.get('/actions_for_date', { params: { date } })
}

/** 获取某动作下所有可用的日期 */
export function getDatesForAction(actionId) {
  return api.get('/dates_for_action', { params: { action_id: actionId } })
}

/** 查找匹配条件的样本 */
export function findSample(date, actionId, order = 0) {
  return api.get('/find_sample', { params: { date, action_id: actionId, order } })
}

/** 获取某日期某动作下所有可用的完成序数 */
export function getOrdinalsForDateAction(date, actionId) {
  return api.get('/ordinals_for_date_action', { params: { date, action_id: actionId } })
}

export default api
