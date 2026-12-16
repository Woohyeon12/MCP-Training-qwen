// KTL supplies names, descriptions and arguments for both the GUI and stdio.
const labels={
  focus:'연계할 기업 지표',
  company_name:'기업명 또는 종목코드',names:'기업명 또는 종목코드 · 한 줄에 한 곳',sector:'등록 업종명 또는 일부',
  group:'공시 기업집단명',left:'첫 번째 기업',right:'두 번째 기업',term:'검색어',query:'검색어',domain:'검색 대상',
  measure:'수치 종류',year_from:'시작 연도',year_to:'종료 연도',by:'집계 단위',month_from:'시작월 · 같은 해 선택 시',
  month_to:'종료월 · 같은 해 선택 시',limit:'표시 수',field:'검색 범위',applicate_number:'출원번호',
  top_n:'상위 순위',recent_years:'최근 연수 · 주제별 최신 발행연도 기준',cn:'논문 ID',url_md5:'기사 ID',plan_json:'분석 계획 JSON'
};
const domains=['기업','특허','논문','뉴스','유사도','분석'];
const internal=new Set(['ask_ktl_alpha','ktl_chat_status','read_result_table']);
const year=new Date().getFullYear()-1;
const defaults={
  year_from:year,year_to:year,
  plan_json:JSON.stringify({steps:[{op:'patent_count',years:[year-1,year]},{op:'compare',from:1}]})
};

function field(key,spec,required){
  const kind=spec.anyOf?.find(item=>item.type!=='null')?.type??spec.type;
  const type=spec.enum?'choice':kind==='array'?'organizations':kind==='integer'?'number':'text';
  const label=(labels[key]??spec.title??key)+(required||spec.default!=null&&spec.default!==''?'':' (선택)');
  return {key,label,type,required,value:spec.default??(required?defaults[key]:undefined)??spec.enum?.[0]??'',
    ...(spec.enum?{choices:spec.enum}:{})};
}

export function catalog(tools){
  return tools.filter(t=>!internal.has(t.name)).map(t=>{
    const [header,...help]=(t.description||'').trim().split(/\r?\n/);
    const [domain,name]=header.split(' · ');
    const schema=t.inputSchema;
    const fields=Object.entries(schema.properties).filter(([k])=>!['model','context'].includes(k))
      .map(([key,spec])=>field(key,spec,schema.required?.includes(key)??false));
    return {id:t.name,domain:name?domain:'기타',name:name||t.name,
      description:name?help.join(' ').trim():header,fields};
  }).sort((a,b)=>domains.indexOf(a.domain)-domains.indexOf(b.domain));
}
