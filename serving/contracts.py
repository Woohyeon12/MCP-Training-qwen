"""Reject undeclared or mistyped arguments before either SDK coerces them."""

import re

from jsonschema import Draft202012Validator


def validate(name, args, schema):
    if not isinstance(args, dict):
        raise ValueError("도구 인수는 객체여야 합니다.")
    properties = schema.get("properties", {})
    unknown = set(args) - set(properties)
    if unknown:
        hint = " 기업 기사 내 검색어는 term입니다." if name == "search_portal_news" else ""
        raise ValueError(
            f"{name}에서 지원하지 않는 조회 조건입니다. {', '.join(sorted(unknown))}.{hint}"
        )
    error = next(Draft202012Validator(schema).iter_errors(args), None)
    if error:
        missing = sorted(set(schema.get("required", ())) - set(args))
        keys = missing or list(map(str, error.absolute_path))
        raise ValueError(f"{name} 입력을 확인해 주세요. {', '.join(keys)}")
    codes = [args[k] for k in ("stock_code", "left_code", "right_code") if k in args]
    if "stock_codes" in args:
        if not isinstance(args["stock_codes"], list) or not args["stock_codes"]:
            raise ValueError("기업 목록이 비어 있습니다.")
        codes.extend(args["stock_codes"])
    if any(not isinstance(c, str) or not re.fullmatch(r"[0-9]{6}", c) for c in codes) or len(
        set(codes)
    ) != len(codes):
        raise ValueError("기업별 조회에는 확인한 여섯 자리 종목코드를 각각 입력해 주세요.")
    if name == "search_company" and not any(
        str(args.get(k) or "").strip() for k in ("company_name", "business_number")
    ):
        raise ValueError("기업명 또는 사업자등록번호를 입력해 주세요.")
    if "query" in args and not str(args["query"] or "").strip():
        raise ValueError("검색어가 비어 있습니다.")
    if "limit" in args and (type(args["limit"]) is not int or not 1 <= args["limit"] <= 100):
        raise ValueError("표시 건수는 1~100건입니다. 전체 건수는 검색 결과의 일치 건수를 사용하세요.")
    for lower, upper, exclusive in (
        ("date_from", "date_to_exclusive", True),
        ("year_from", "year_to", False),
    ):
        a, b = args.get(lower), args.get(upper)
        if a and b and (a > b or exclusive and a == b):
            raise ValueError("조회 기간의 시작과 끝을 확인해 주세요.")
