import type { Preset, TrainConfig } from '../../api'

const LAYA_ONLY = ['label_smoothing', 'class_weights', 'freeze_layers']
const LR_KEYS = ['lr', 'lr_encoder', 'lr_head']

/** Lays a saved preset over a config. Keys the chosen model does not have are skipped, so the result stays valid. */
export function applyPresetSettings(config: TrainConfig, settings: Preset['settings']): TrainConfig {
  const laya = Boolean(config.laya)
  const hyper: Record<string, unknown> = { ...config.hyper }
  for (const [key, value] of Object.entries(settings.hyper ?? {})) {
    if (LR_KEYS.includes(key) && !(key in config.hyper)) continue
    if (LAYA_ONLY.includes(key) && !laya) continue
    hyper[key] = value
  }
  const next: TrainConfig = { ...config, hyper: hyper as TrainConfig['hyper'] }
  if (settings.laya && config.laya) next.laya = { ...config.laya, ...settings.laya }
  if (settings.lora && config.lora) next.lora = { ...config.lora, ...settings.lora }
  if (settings.after) next.after = { ...settings.after }
  const data = { ...config.data }
  if (settings.data?.recipe) data.recipe = { ...settings.data.recipe }
  if (settings.data?.extra_datasets) data.extra_datasets = settings.data.extra_datasets
  next.data = data
  return next
}
