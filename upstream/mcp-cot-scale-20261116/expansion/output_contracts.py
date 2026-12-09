"""Public output contracts, shared by annotator, reviewer and student."""
from copy import deepcopy

OUTPUT_CONTRACTS = [
    '출력 계약: total_matched_in_snapshot와 rows를 반환한다. rows 원소는 stock_code, business_number, company_name, industry, sector, market이다. 이름 부분일치 후보를 특정 법인으로 임의 확정하지 않는다.',
    '출력 계약: matched_selected_count, known_company_in_split, rows를 반환한다. rows에는 applicate_number, title, application_date, reg_status, ipc_codes만 있고 technical_field/problem/solution/effects 본문은 없다. 본문이 필요하면 관측한 출원번호로 상세 도구를 호출한다. 선택 문서 수와 연간 전체 출원 집계는 다르다.',
    '출력 계약: year_counts의 year/distinct_applications와 total, filters, known_company_in_split, count_scope를 반환한다. 이는 캡처한 연간 전체 집계이며 선택 특허 목록의 길이가 아니다. 기업이 미확인인 경우 total=null이다.',
    '출력 계약: matched_snapshot_count, rows, citation_definition을 반환한다. rows 원소는 cn, title, pubyear, abstract(최대 900자), cited_by_distinct, doi, _abstract_chars_captured, _abstract_truncated_in_search이다. 검색 목록에는 소속 정보가 없다. 소속 또는 검색에서 잘린 초록을 확인하려면 관측한 cn으로 상세 도구를 호출한다. 검색 적중은 주제 관련성의 증명이 아니다.',
    '출력 계약: matched_captured_count, full_window_count_distinct_url, full_count_scope, rows, known_company_in_split, count_scope_note를 반환한다. rows 원소는 id, url_md5, title, content(최대 1200자), date, url이다. 본문 확인이 필요하면 관측한 url_md5로 상세 도구를 호출한다. 전체 구간 집계와 분할된 캡처 문서 수는 모집단이 다르다.',
    '출력 계약: found=false 또는 found=true와 metadata, detail(technical_field/problem/solution/effects), ipc_codes, field_metadata, selected_version, captured_version_count를 반환한다. field_metadata는 present/captured/source 길이와 어댑터 잘림을 설명한다. null 본문을 확보된 내용으로 취급하지 않는다. 잘린 캡처는 원문 전체라고 단정하지 않는다.',
    '출력 계약: found와 row를 반환한다. row에는 원천 논문 메타데이터와 소속 정보, 캡처 초록, cited_by_distinct가 포함될 수 있다. 실제 row의 필드와 null 여부를 확인한다. 검색보다 긴 캡처 초록이 가능하지만 원문 전체 확보를 보증하지 않는다.',
    '출력 계약: found와 row를 반환한다. row에는 원천 기사 식별자, 제목, 날짜, URL 및 캡처 content가 포함된다. 검색 목록의 1200자 제한과 상세 캡처 분량은 다를 수 있다. 상세 캡처도 원문 전체의 완전성을 보증하지 않는다.',
]

def enrich_tools(tools):
    result=deepcopy(tools)
    for t in result:
        index=int(t['name'].rsplit('__op_',1)[1])-1
        if '출력 계약:' not in t['description']:
            t['description']+=' '+OUTPUT_CONTRACTS[index]
    return result

def enrich_state(state):
    result=dict(state)
    result['tools']=enrich_tools(state['tools'])
    return result
