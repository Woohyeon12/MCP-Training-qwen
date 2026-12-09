"""Executable schema variants over unchanged, real captured MCP results."""
from copy import deepcopy
from datetime import date,timedelta
import hashlib,json
ID_FIELDS={'stock_code','business_number','applicate_number','cn','url_md5'}
ALIASES={'company_name':'organization','business_number':'registration_key','stock_code':'entity_key','term':'search_terms',
 'date_from':'start_day','date_to_exclusive':'end_before','year_from':'first_year','year_to':'last_year',
 'min_citations':'citation_floor','limit':'max_rows','ipc_prefix':'classification_prefix','query':'terms',
 'cn':'paper_key','applicate_number':'application_key','url_md5':'article_key'}
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def obj(properties,required):return {'type':'object','properties':properties,'required':required,'additionalProperties':False}
def clean(value):
    value=deepcopy(value)
    if isinstance(value,dict):value.get('_scope',{}).pop('benchmark_split',None)
    return value
def validate(value,schema,path='$'):
    if 'anyOf' in schema:
        for alternative in schema['anyOf']:
            try:validate(value,alternative,path)
            except ValueError:continue
            else:break
        else:raise ValueError('schema_anyOf:'+path)
    t=schema.get('type');kinds=t if isinstance(t,list) else [t]
    checks={'object':isinstance(value,dict),'array':isinstance(value,list),'string':isinstance(value,str),'integer':isinstance(value,int) and not isinstance(value,bool),'number':isinstance(value,(int,float)) and not isinstance(value,bool),'boolean':isinstance(value,bool),'null':value is None}
    if t and not any(checks.get(k,False) for k in kinds):raise ValueError('schema_type:'+path)
    if 'enum' in schema and value not in schema['enum']:raise ValueError('schema_enum:'+path)
    if isinstance(value,(int,float)) and not isinstance(value,bool):
        if 'minimum' in schema and value<schema['minimum']:raise ValueError('schema_minimum:'+path)
        if 'maximum' in schema and value>schema['maximum']:raise ValueError('schema_maximum:'+path)
    if isinstance(value,str):
        if len(value)<schema.get('minLength',0) or len(value)>schema.get('maxLength',float('inf')):raise ValueError('schema_string_length:'+path)
    if isinstance(value,list):
        if len(value)<schema.get('minItems',0) or len(value)>schema.get('maxItems',float('inf')):raise ValueError('schema_array_length:'+path)
    if isinstance(value,dict):
        p=schema.get('properties',{})
        if schema.get('additionalProperties') is False and set(value)-set(p):raise ValueError('schema_extra:'+path)
        for k in schema.get('required',[]):
            if k not in value:raise ValueError('schema_required:'+path+'.'+k)
        for k,v in value.items():
            if k in p:validate(v,p[k],path+'.'+k)
    if isinstance(value,str) and schema.get('format')=='date':date.fromisoformat(value)
    if isinstance(value,list) and 'items' in schema:
        for i,v in enumerate(value):validate(v,schema['items'],path+f'[{i}]')

class Interface:
    def __init__(self,pair_id,split,catalog):
        self.style=int(digest(pair_id)[:8],16)%3 if split=='train' else 3 if split=='val' else 4
        self.pair_id=pair_id;self.original={t['name']:t for t in catalog};self.tools=[];self.to_original={};self.to_alias={}
        for index,t in enumerate(catalog):
            old=t['name'];namespace=digest([pair_id,old])[:10];name='mcp_'+namespace+'__op_'+str(index+1)
            self.to_original[name]=old;self.to_alias[old]=name
            schema=self.schema(old,t['input_schema'])
            wrapper=('result','payload','(최상위)','response.body','output.data')[self.style]
            boundary='이 인터페이스의 through_day는 종료일 포함이며 원천 날짜 필터로 변환된다.' if self.style in (1,3) else '이 인터페이스의 end_before는 종료일 미포함이다.'
            desc=t['description']+' '+boundary+' 출력은 '+wrapper+' 안에 원천 응답을 담는다. rows는 목록, row는 단일 문서다. entity_key에는 관측한 stock_code, paper_key에는 관측한 cn(논문 식별자), application_key에는 applicate_number, article_key에는 url_md5를 사용한다. 원천 수치·문서 내용·범위 표시는 그대로 보존한다.'
            self.tools.append({'name':name,'description':desc,'parameters':schema})
        self.by_name={t['name']:t for t in self.tools}
    def alias_key(self,k):return 'through_day' if k=='date_to_exclusive' and self.style in (1,3) else ALIASES[k]
    def pack(self,flat):
        if self.style==0:return flat
        if self.style==1:return {'criteria':flat}
        identity={self.alias_key(k) for k in ID_FIELDS}
        a={k:v for k,v in flat.items() if k in identity};b={k:v for k,v in flat.items() if k not in identity}
        if self.style==2:return {'identity':a,'filters':b}
        if self.style==3:return {'request':{'subject':a,'conditions':b}}
        return {'target_ids':a,'selection':b}
    def flat(self,args):
        if self.style==0:return args
        if self.style==1:return args['criteria']
        if self.style==2:return {**args['identity'],**args['filters']}
        if self.style==3:return {**args['request']['subject'],**args['request']['conditions']}
        return {**args['target_ids'],**args['selection']}
    def schema(self,name,old):
        props={};required=[]
        for k,s in old['properties'].items():
            s=deepcopy(s);s.pop('title',None)
            if k in ('date_from','date_to_exclusive'):
                s['format']='date'
                if k=='date_to_exclusive' and self.style in (1,3) and 'default' in s:s['default']=(date.fromisoformat(s['default'])-timedelta(days=1)).isoformat()
            props[self.alias_key(k)]=s
            if k in old.get('required',[]):required.append(self.alias_key(k))
        if self.style==0:return obj(props,required)
        if self.style==1:return obj({'criteria':obj(props,required)},['criteria'])
        ids={self.alias_key(k) for k in ID_FIELDS};a={k:v for k,v in props.items() if k in ids};b={k:v for k,v in props.items() if k not in ids}
        x=obj(a,[k for k in required if k in ids]);y=obj(b,[k for k in required if k not in ids])
        if self.style==2:return obj({'identity':x,'filters':y},['identity','filters'])
        if self.style==3:return obj({'request':obj({'subject':x,'conditions':y},['subject','conditions'])},['request'])
        return obj({'target_ids':x,'selection':y},['target_ids','selection'])
    def encode(self,name,args):
        flat={}
        for k,v in args.items():
            if k=='date_to_exclusive' and self.style in (1,3) and v:v=(date.fromisoformat(v)-timedelta(days=1)).isoformat()
            flat[self.alias_key(k)]=v
        return {'name':self.to_alias[name],'arguments':self.pack(flat)}
    def decode(self,name,args):
        if name not in self.to_original:raise ValueError('unknown_tool:'+name)
        validate(args,self.by_name[name]['parameters'])
        reverse={self.alias_key(k):k for k in self.original[self.to_original[name]]['input_schema']['properties']}
        result={}
        for k,v in self.flat(args).items():
            original=reverse[k]
            if original=='date_to_exclusive' and self.style in (1,3) and v:v=(date.fromisoformat(v)+timedelta(days=1)).isoformat()
            result[original]=v
        return self.to_original[name],result
    def wrap(self,out):
        if self.style==0:return {'result':out}
        if self.style==1:return {'payload':out}
        if self.style==2:return out
        if self.style==3:return {'response':{'body':out}}
        return {'output':{'data':out}}
    def call(self,name,args,backend):
        original,decoded=self.decode(name,args)
        return self.wrap(clean(backend[original](**decoded)))
