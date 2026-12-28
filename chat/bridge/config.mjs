import {readFileSync} from 'node:fs';

const config = JSON.parse(readFileSync(new URL('../../config/model.json', import.meta.url), 'utf8'));
export const chat = config.chat;
export const timeoutMs = chat.timeout_seconds * 1000;
export const enabledModel = id => id === 'base' || (id === 'grpo' && chat.models.grpo.enabled === true);

export function modelOptions(info) {
  return (info.active_models ?? ['base']).filter(enabledModel).map(id => {
    // A shared GPU can still have an invalid adapter. The legacy worker reports only the base.
    const worker = info.model_workers?.[id] ?? (id === 'base' ? info.model_worker : null);
    const cycle = Number.isInteger(worker?.cycle) ? ' ' + worker.cycle + '주기' : '';
    return {
      id, label: chat.models[id].label + cycle, state: worker?.state ?? 'offline',
      gpu: worker?.gpu, shared: worker?.shared === true
    };
  });
}
