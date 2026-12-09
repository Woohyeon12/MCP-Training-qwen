"""Decode transport-level argument JSON without changing any observed values."""
from copy import deepcopy
import json
def public_history(messages):
    result=deepcopy(messages)
    for m in result:
        if m.get('content') is None:m['content']=''
        for call in m.get('tool_calls',[]):
            f=call.get('function',call);args=f.get('arguments',{})
            if isinstance(args,str):args=json.loads(args)
            if not isinstance(args,dict):raise ValueError('Historical tool arguments must decode to an object')
            f['arguments']=args
    return result
