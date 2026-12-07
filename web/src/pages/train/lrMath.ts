import type { TrainConfig } from '../../api'

export const lrText = (value: number) => value.toExponential(1).replace('.0e', 'e').replace('e-', 'e−')

/** Sets the learning rate(s) of a config to one value. Laya keeps the ratio between its two. */
export function withLearningRate(config: TrainConfig, lr: number): TrainConfig {
  const round = (value: number) => Number(value.toPrecision(3))
  const hyper = { ...config.hyper }
  if (hyper.lr_head !== undefined || hyper.lr_encoder !== undefined) {
    const ratio = hyper.lr_head && hyper.lr_encoder ? hyper.lr_encoder / hyper.lr_head : 0.25
    hyper.lr_head = round(lr)
    hyper.lr_encoder = round(lr * ratio)
  } else {
    hyper.lr = round(lr)
  }
  return { ...config, hyper }
}
