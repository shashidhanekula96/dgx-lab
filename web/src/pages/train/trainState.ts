import type { TrainState } from '../../api'
import type { Tone } from '../../lib/tone'

export const STATE_LABEL: Record<TrainState, string> = {
  queued: 'Queued',
  running: 'Running',
  succeeded: 'Done',
  failed: 'Failed',
  cancelled: 'Stopped',
  interrupted: 'Interrupted',
}

export function stateTone(state: TrainState): Tone {
  if (state === 'succeeded') return 'ok'
  if (state === 'failed') return 'fail'
  if (state === 'cancelled' || state === 'interrupted') return 'warn'
  return 'info'
}

export const PHASE_LABEL: Record<string, string> = {
  preparing: 'Preparing the data',
  training: 'Training',
  evaluating: 'Checking validation',
  saving: 'Saving',
  merging: 'Merging the add-on',
  registering: 'Adding the model',
  done: 'Done',
}

