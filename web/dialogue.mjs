// The planner selects the source. This module only serializes the active chat.
import limits from '../config/execution.json' with {type: 'json'};

const {history_turns: MAX_TURNS, history_bytes: MAX_BYTES, history_reply_chars: MAX_REPLY} = limits.execution;
export const maxQuestionChars = limits.execution.max_question_chars;
const encoder = new TextEncoder();

function isHandle(value) {
  return typeof value === 'string' && /^[\w-]{32}$/.test(value);
}

export function selectedTable(input) {
  return input?.selected === true && isHandle(input.reportKey) ? input.reportKey : '';
}

function sanitizeTurn(item) {
  if (typeof item?.user !== 'string' || !item.user.trim() || item.user.length > maxQuestionChars) return null;
  const turn = {user: item.user};
  if (typeof item.assistant === 'string' && item.assistant.trim()) {
    const chars = Array.from(item.assistant);
    turn.assistant = chars.length > MAX_REPLY
      ? chars.slice(0, MAX_REPLY - 1).join('') + '…'
      : item.assistant;
    if (item.clarification === 'yes') turn.clarification = 'yes';
  }
  for (const key of ['refined', 'reset']) {
    if (item[key] === 'yes') turn[key] = 'yes';
  }
  for (const key of ['recapKey', 'reportKey']) {
    if (isHandle(item[key])) turn[key] = item[key];
  }
  return turn;
}

// The bridge repeats this check for direct API clients. Never skip an intervening
// turn, since that would silently change the meaning of a relative turn number.
export function recentHistory(input) {
  if (!Array.isArray(input)) return [];
  const recent = [];
  let remaining = MAX_BYTES - 2; // JSON array brackets
  for (const item of input.slice(-MAX_TURNS).reverse()) {
    const turn = sanitizeTurn(item);
    if (!turn) break;
    remaining -= encoder.encode(JSON.stringify(turn)).length + (recent.length ? 1 : 0);
    if (remaining < 0) break;
    recent.unshift(turn);
    if (turn.reset === 'yes') break;
  }
  return recent;
}

// Retain readable text and opaque keys, never table rows, hidden text or traces.
function visibleTurn(turn, model) {
  const entry = {user: turn.question};
  const answer = turn.kind === 'compare_models'
    ? turn.modelRuns?.[model]?.answer ?? turn.answer?.models?.find(item => item.model === model)?.answer
    : turn.answer;
  if (turn.error || answer?.model !== model) return entry;

  if (answer.timing?.refined) entry.refined = 'yes';
  if (answer.timing?.context?.reset === true) entry.reset = 'yes';
  if (['complete', 'partial'].includes(answer.state)) {
    entry.reportKey = answer.reportKey;
    entry.recapKey = answer.recapKey;
  }
  if (['answered', 'complete'].includes(answer.state)) {
    entry.assistant = answer.blocks
      ?.filter(b => b.kind === 'text' && !b.fold && !b.citations && typeof b.value === 'string')
      .map(b => b.value).join('\n');
  } else if (answer.state === 'needs_input' &&
             (answer.route === 'clarify' || (!answer.route && answer.mode === '35B 조건 확인'))) {
    entry.assistant = answer.note;
    entry.clarification = 'yes';
  } else if (['needs_input', 'partial'].includes(answer.state) &&
             typeof answer.note === 'string' && answer.note.trim()) {
    entry.assistant = [answer.heading, answer.note].filter(Boolean).join('\n');
  }
  return entry;
}

export function chatDialogue(_question, turns, state = {}, model = 'base') {
  const selected = selectedTable(state);
  const messages = [];
  for (let i = turns.length - 1; i >= 0 && messages.length < MAX_TURNS; i--) {
    const turn = turns[i];
    // A question asked only of the other model must not become a follow-up premise.
    if (turn.kind === 'alpha' && turn.model && turn.model !== model) continue;
    if (!turn.pending && ['alpha', 'compare_models'].includes(turn.kind)) {
      messages.unshift(visibleTurn(turn, model));
    }
  }
  const history = recentHistory(messages);
  const result = selected ? {selected: true, reportKey: selected} : {};
  if (history.length) result.history = history;
  return result;
}

// A comparison runs two ordinary chat requests. Never copy a saved table
// or the other model's answer into the sibling request.
export function requestsFor(query, turns, selected) {
  if (query.kind !== 'alpha') return [query];
  const targets = query.model === 'compare' ? ['base', 'grpo'] : [query.model ?? 'base'];
  return targets.map(model => {
    const pin = selected?.model === model ? {...selected, selected: true} : {};
    const dialogue = chatDialogue(query.question, turns, pin, model);
    const request = {...query, model};
    if (Object.keys(dialogue).length) request.dialogue = dialogue;
    return request;
  });
}
