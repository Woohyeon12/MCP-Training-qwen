import {readFileSync} from 'node:fs';

const config = JSON.parse(readFileSync(new URL('../../config/model.json', import.meta.url), 'utf8'));
export const chat = config.chat;
export const timeoutMs = chat.timeout_seconds * 1000;
export const enabledModel = id => id === 'base' || (id === 'grpo' && chat.models.grpo.enabled === true);
