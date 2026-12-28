from llm_eval.utils.prompt_template import default_cot_parser, extract_final_answer


def test_extracts_korean_answer_with_halfwidth_colon():
    assert extract_final_answer("풀이 과정입니다.\n정답: ②") == "②"


def test_extracts_korean_answer_with_fullwidth_colon():
    assert extract_final_answer("풀이 과정입니다.\n정답：②") == "②"


def test_extracts_korean_answer_with_markdown_bold_marker():
    assert extract_final_answer("풀이 과정입니다.\n**정답:** ②") == "②"
    assert extract_final_answer("풀이 과정입니다.\n**정답**: ②") == "②"


def test_extracts_last_marker_not_candidate_mentioned_in_reasoning():
    raw = "후보를 검토하면 답: ①일 수도 있습니다.\n최종 정답: ②"
    assert extract_final_answer(raw) == "②"


def test_does_not_treat_marker_inside_korean_word_as_answer_marker():
    raw = "응답: 이것은 최종답변 마커가 아닙니다"
    assert extract_final_answer(raw) == raw


def test_extracts_english_answer_markers():
    assert extract_final_answer("Reasoning.\nAnswer: 42") == "42"
    assert extract_final_answer("Reasoning.\nFinal Answer: 42") == "42"


def test_returns_original_output_when_no_marker():
    assert extract_final_answer("마커가 없는 출력") == "마커가 없는 출력"


def test_default_cot_parser_uses_final_marker():
    raw = "후보를 검토하면 답: ①일 수도 있습니다.\n최종 정답: ②"
    chain_of_thought, final_answer = default_cot_parser(raw)
    assert final_answer == "②"
    assert "후보를 검토하면" in chain_of_thought
