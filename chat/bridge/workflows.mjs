import {catalog} from './live.mjs';
import {enabledModel} from './config.mjs';
import {maxQuestionChars, recentHistory, selectedTable} from '../../web/dialogue.mjs';

export function retiredModel(request) {
  return request?.kind === 'compare_models' ||
    [request?.model, request?.args?.model].some(id => id !== undefined && !enabledModel(id));
}

// A saved result is a candidate in history. Only a manual selection pins a table.
function planRequest({question, dialogue, compareTerm, model = 'base'}) {
  if (typeof question !== 'string' || !question.trim() || question.trim().length > maxQuestionChars) {
    throw Error('질문은 1~'+maxQuestionChars.toLocaleString('ko-KR')+'자로 입력해 주세요.');
  }
  const context = selectedTable(dialogue);
  const history = recentHistory(dialogue?.history);
  const args = {question: question.trim(), model, context};
  if (history.length) args.history = history;
  if (compareTerm !== undefined) {
    if (!context || typeof compareTerm !== 'string' || !compareTerm.trim() || compareTerm.length > 100) {
      throw Error('원본 결과와 비교할 검색어를 확인하세요.');
    }
    args.compare_term = compareTerm.trim();
  }
  return args;
}

async function toolRequest(mcp, {kind, args = {}}) {
  const tool = catalog(await mcp.connect()).find(item => item.id === kind);
  if (!tool) throw Error('PC 로컬 도구 목록에서 선택해 주세요.');
  const fields = new Set(tool.fields.map(field => field.key));
  if (!args || typeof args !== 'object' || Array.isArray(args) || Object.keys(args).some(k => !fields.has(k))) {
    throw Error('도구의 입력 항목을 확인하세요.');
  }
  return args;
}

export async function respond(mcp, request, progress = () => {}, onPlan, onUpdate) {
  if (retiredModel(request)) throw Error('현재 서비스에서 지원하지 않는 모델입니다.');
  const chat = request.kind === 'alpha';
  const tool = chat ? 'ask_ktl_alpha' : request.kind;
  const args = chat ? planRequest(request) : await toolRequest(mcp, request);
  if (!chat) progress('PC에서 자료를 읽고 계산합니다.');
  else if (args.history) progress('35B가 이전 자료의 필요 여부와 실행계획을 함께 판단하고 있습니다.');
  else progress('35B가 질문에 필요한 조회와 계산을 계획하고 있습니다.');

  const result = await mcp.call(tool, args, onPlan, onUpdate);
  if (result.sourceMode !== 'local' || (chat && result.model !== args.model)) {
    throw Error('실행 모델 또는 자료 출처를 확인할 수 없습니다.');
  }
  return result;
}
