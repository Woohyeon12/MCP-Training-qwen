import {parseArgs} from 'node:util';
import {pathToFileURL} from 'node:url';
import {KtlMcp} from './mcp.mjs';
import {respond} from './bridge/workflows.mjs';

export async function run(client, argv) {
  const {positionals, values} = parseArgs({
    args: argv, allowPositionals: true,
    options: {model: {type: 'string'}, args: {type: 'string'}},
  });
  const [action, value] = positionals;
  if (positionals.length === 1 && !Object.keys(values).length) {
    if (action === 'tools') return client.connect();
    if (action === 'status') return client.call('ktl_chat_status');
  }
  if (positionals.length === 2 && action === 'ask' && values.args === undefined) {
    return respond(client, {kind: 'alpha', question: value, model: values.model ?? 'base'});
  }
  if (positionals.length === 2 && action === 'call' && values.model === undefined && value !== 'alpha') {
    return respond(client, {kind: value, args: JSON.parse(values.args ?? '{}')});
  }
  throw Error('Usage: mcp status | tools | ask QUESTION [--model base|grpo] | call TOOL [--args JSON]');
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const client = new KtlMcp();
  try {
    const result = await run(client, process.argv.slice(2));
    console.log(JSON.stringify(result, null, 2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  } finally {
    client.close();
  }
}
