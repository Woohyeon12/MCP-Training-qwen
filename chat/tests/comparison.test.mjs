import test from 'node:test';
import assert from 'node:assert/strict';
import {chat, modelOptions} from '../bridge/config.mjs';
import {respond} from '../bridge/workflows.mjs';
import {requestsFor} from '../../web/dialogue.mjs';
import {completeTables} from '../../web/export.mjs';
import {modelStatus} from '../../web/presentation.mjs';

const query = {kind: 'alpha', question: '이전 표 요약', model: 'compare'};
const run = (model, key) => ({
  answer: {
    model, state: 'complete', reportKey: key.repeat(32),
    blocks: [{kind: 'text', value: model}]
  }
});

test('shared GPU appears once and a missing adapter never inherits base readiness', t => {
  const prior = chat.models.grpo.enabled;
  t.after(() => { chat.models.grpo.enabled = prior; });
  chat.models.grpo.enabled = true;
  const base = {gpu: 1, shared: true, state: 'ready'};
  const info = {active_models: ['base', 'grpo'], model_worker: base,
    model_workers: {base, grpo: {...base, cycle: 10}}};
  const options = modelOptions(info);
  assert.equal(modelStatus(options), 'GPU 1 공유 · 준비됨');
  assert.equal(modelStatus([options[1]]), 'GPU 1 준비됨');
  assert.match(options[1].label, /10주기$/);
  info.model_workers.grpo.state = 'unverified';
  assert.match(modelStatus(modelOptions(info)), /GRPO.*체크포인트 미확인/);
  delete info.model_workers.grpo;
  assert.equal(modelOptions(info)[1].state, 'offline');
  chat.models.grpo.enabled = false;
  assert.deepEqual(modelOptions(info), [options[0]]);
});

test('switching models keeps each single-model question in its own dialogue', () => {
  const turns = ['base', 'grpo'].map(model => ({
    kind: 'alpha', model, question: model + ' 전용', ...run(model, model[0])
  }));
  for (const {model, dialogue} of requestsFor(query, turns)) {
    assert.deepEqual(dialogue.history.map(t => t.user), [model + ' 전용']);
  }
});

test('parallel model requests only reference their own previous results', () => {
  const modelRuns = {base: run('base', 'a'), grpo: run('grpo', 'b')};
  const turns = [{kind: 'compare_models', question: '분석', modelRuns}];
  const requests = requestsFor(query, turns);
  assert.deepEqual(requests.map(r => r.model), ['base', 'grpo']);
  for (const request of requests) {
    const {model, question, dialogue} = request;
    assert.equal(question, query.question);
    assert.deepEqual(dialogue.history, [{
      user: '분석', assistant: model, reportKey: modelRuns[model].answer.reportKey
    }]);
  }
  const pin = {model: 'grpo', reportKey: 'g'.repeat(32)};
  const [base, grpo] = requestsFor(query, [], pin);
  assert.equal(base.dialogue, undefined);
  assert.equal(grpo.dialogue.reportKey, pin.reportKey);
});

test('the bridge requires opt-in and verifies the model returned by the worker', async t => {
  const prior = chat.models.grpo.enabled;
  t.after(() => { chat.models.grpo.enabled = prior; });
  const [base, grpo] = requestsFor(query, []);
  const mcp = {call: async (_tool, {model}) => ({sourceMode: 'local', model})};
  chat.models.grpo.enabled = false;
  await assert.rejects(respond(mcp, grpo), /지원하지/);
  chat.models.grpo.enabled = true;
  const answers = await Promise.all([respond(mcp, base), respond(mcp, grpo)]);
  assert.deepEqual(answers.map(a => a.model), ['base', 'grpo']);
  await assert.rejects(respond({call: async () => answers[0]}, grpo), /실행 모델/);
  await assert.rejects(respond(mcp, {...base, model: 'unknown'}), /지원하지/);
});

test('export loads a truncated table from the originating model', async () => {
  const reportKey = 'g'.repeat(32);
  const preview = {kind: 'table', rowCount: 2, rows: [[1]], title: '목록', keys: ['n'], reportKey};
  const result = await completeTables({model: 'grpo', blocks: [preview]}, async (key, model) => {
    assert.deepEqual([key, model], [reportKey, 'grpo']);
    return {keys: ['n'], rows: [[1], [2]]};
  });
  assert.equal(result.blocks[0].rows.length, 2);
});
