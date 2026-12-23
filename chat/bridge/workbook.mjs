import limits from '../../config/execution.json' with {type:'json'};
import {spawn} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {python} from './sources.mjs';
import {previewTable} from '../../web/presentation.mjs';
import {analyze} from '../../web/insights.mjs';

const script=fileURLToPath(new URL('../sources/workbook.py',import.meta.url));
export async function workbook({question,answer,model}){
  const tables=answer.blocks.filter(b=>b.kind==='table'&&b.rows?.length);
  if(!tables.length||tables.length>32||tables.some(t=>t.columns.length>80||
     t.rows.length>limits.execution.max_rows||t.rowCount>t.rows.length||t.rows.some(row=>row.length!==t.columns.length)))
    throw Error('전체 표와 조회 범위를 확인하세요.');
  const report=analyze(question,answer,model);
  const payload=JSON.stringify({report,tables:tables.map(previewTable).map(({title,columns,keys,rows,citations})=>({title,columns,keys,rows,citations:!!citations}))});
  return new Promise((resolve,reject)=>{
    const proc=spawn(python,['-I','-B','-X','utf8',script],{windowsHide:true,shell:false,timeout:45000,
      stdio:['pipe','pipe','pipe']});
    const bytes=[];
    let detail='';
    proc.stdout.on('data',b=>bytes.push(b));
    proc.stderr.on('data',b=>{detail+=String(b).slice(0,512);});
    proc.on('error',()=>reject(Error('PC의 Excel 생성 환경을 확인하세요.')));
    proc.stdin.on('error',()=>reject(Error('Excel로 보낼 자료를 읽지 못했습니다.')));
    proc.once('close',code=>{
      if(code===0&&bytes.length)return resolve(Buffer.concat(bytes));
      reject(Error(detail.includes('xlsxwriter')?'PC에 XlsxWriter 설치가 필요합니다.':'Excel 문서 생성 중 문제가 발생했습니다.'));
    });
    proc.stdin.end(payload);
  });
}
