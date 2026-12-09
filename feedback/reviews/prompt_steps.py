"""재작성한 판단 문구에 실제 선행 행·필드·후속 조회가 연결되는지 검산한다."""
import re
from qa_panel import TARGET  # 이미 실행 중인 감독 프로세스도 같은 표본 크기를 읽는다.

FIELD_ALIASES={"applicate_number":("출원번호","출원식별자"),"cn":("논문번호","논문식별자","논문관리번호"),
               "url_md5":("기사식별자","뉴스식별자","url해시","기사해시","주소해시")}
RANK_NAMES={1:("첫번째","첫째","첫자료","첫행","첫항목"),2:("두번째","둘째"),3:("세번째","셋째")}


def binding_proof(outline,links):
    proof=[]
    for link in links:
        rank=link["rank"];field=link["field"];source=link["source"]
        valid=[]
        for step in outline:
            t=re.sub(r"\s+","",step["text"].casefold());tokens=t.replace("_","")
            has_rank=(any(v in t for v in RANK_NAMES.get(rank,())) or re.search(fr"(?<!\d){rank}(?:번째|번(?:째)?행|순위|위(?:의|에)|행)",t)
                      or re.search(fr"(?:/rows/{rank-1}/|rows\[{rank-1}\])",t))
            has_field=any(v in tokens for v in (field.replace("_",""),*FIELD_ALIASES.get(field,()))) if field!="cn" else (
                re.search(r"(?<![a-z0-9_])cn(?![a-z0-9_])",t) or any(v in tokens for v in FIELD_ALIASES[field]))
            has_source=(re.search(fr"(?<![a-z0-9_]){re.escape(source)}(?![a-z0-9_])",t) or
                        (not link["multiple_lists"] and any(x in t for x in ("결과","목록","반환","선행","rows"))))
            has_use=link["destination"].casefold() in t or any(x in t for x in ("상세","후속","인수","인자","매개변수"))
            if has_rank and has_field and has_source and has_use:valid.append(step["id"])
        if not valid:
            raise ValueError(f"{source} 목록의 {rank}번째 행에 있는 {field} 필드와 {link['destination']} 후속 조회의 연결을 같은 단계에 보존하세요")
        proof.append({**link,"covered_by":valid})
    return proof
