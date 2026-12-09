"""Extract an explicit, complete tool decision without treating prose as finish."""
import html,json,re
VERSION='method_policy_parser_v3_native_calls_and_finals'
def parsed_calls(raw,tools=None):
    raw=re.sub(r'<think>.*?</think>','',raw,flags=re.S).strip()
    catalog={t['name']:t.get('parameters',t.get('input_schema',{})) for t in (tools or [])}
    if '<function=' in raw:
        blocks=re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>',raw,re.S)
        if '<tool_call>' in raw and len(blocks)!=raw.count('<tool_call>'):raise ValueError('Incomplete native call block')
        if not blocks:blocks=[raw]
        calls=[]
        for block in blocks:
            fn=re.fullmatch(r'\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*',block,re.S)
            if not fn:raise ValueError('Malformed native function')
            name=fn[1];body=fn[2];parameters=re.findall(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>',body,re.S)
            if re.sub(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>','',body,flags=re.S).strip():raise ValueError('Unparsed native parameter text')
            args={};properties=catalog.get(name,{}).get('properties',{})
            for key,value in parameters:
                if key in args:raise ValueError('Duplicate parameter')
                value=html.unescape(value.strip());schema=properties.get(key,{});kind=schema.get('type')
                kinds=kind if isinstance(kind,list) else [kind]
                kinds+= [v.get('type') for v in schema.get('anyOf',[])]
                if 'string' in kinds and not (value=='null' and 'null' in kinds):
                    try:decoded=json.loads(value)
                    except ValueError:decoded=value
                    args[key]=decoded if isinstance(decoded,str) else value
                else:
                    try:args[key]=json.loads(value)
                    except ValueError:
                        if any(t in kinds for t in ('object','array','integer','number','boolean','null')):raise
                        args[key]=value
            calls.append({'name':name,'arguments':args})
        return calls
    decoder=json.JSONDecoder();found=[];pos=0
    while pos<len(raw):
        starts=[i for i in (raw.find('{',pos),raw.find('[',pos)) if i>=0]
        if not starts:break
        start=min(starts)
        try:value,end=decoder.raw_decode(raw[start:]);pos=start+end
        except ValueError:pos=start+1;continue
        if isinstance(value,dict) and 'tool_calls' in value:
            if not isinstance(value['tool_calls'],list):raise ValueError('tool_calls is not an array')
            found=value['tool_calls'];break
        items=value if isinstance(value,list) else [value]
        for v in items:
            if not isinstance(v,dict):continue
            f=v.get('function',v)
            if not isinstance(f,dict):continue
            name=f.get('name',f.get('tool',f.get('tool_name')))
            has_args=any(k in f for k in ('arguments','parameters','args'))
            flat=set(f)-{'name','tool','tool_name'}
            flat_allowed=name in catalog and flat and flat<=set(catalog[name].get('properties',{}))
            if isinstance(name,str) and (has_args or flat_allowed):found.append(v)
    if not found and not re.search(r'"tool_calls"\s*:\s*\[\s*\]',raw) and raw not in ('[]','```json\n[]\n```'):
        if re.search(r'[\"\x27]tool_calls[\"\x27]\s*:',raw) or '<tool_call' in raw or ('"name"' in raw and '"arguments"' in raw):
            raise ValueError('No complete explicit tool-call decision')
        # A normal native assistant response ends tool use. Evidence coverage,
        # not this prose, decides whether that stop is premature.
        return []
    result=[]
    for c in found:
        f=c.get('function',c)
        if isinstance(f,str):f={**c,'name':f}
        name=f.get('name',f.get('tool',f.get('tool_name')))
        args=f.get('arguments',f.get('parameters',f.get('args')))
        if args is None and name in catalog:
            candidate={k:v for k,v in f.items() if k not in ('name','tool','tool_name')}
            if set(candidate)<=set(catalog[name].get('properties',{})):args=candidate
        if isinstance(args,str):args=json.loads(args)
        if not isinstance(name,str) or not isinstance(args,dict):raise ValueError('Invalid call name/arguments')
        result.append({'name':name,'arguments':args})
    return result
