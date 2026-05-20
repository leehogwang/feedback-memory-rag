from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


OUT = Path("docs/final_report/feedback_memory_presentation.pptx")

WIDE_WIDTH = Inches(13.333)
WIDE_HEIGHT = Inches(7.5)

BG = RGBColor(7, 15, 32)
PANEL = RGBColor(14, 28, 54)
PANEL_2 = RGBColor(18, 40, 76)
PANEL_3 = RGBColor(9, 22, 42)
TEXT = RGBColor(238, 246, 255)
MUTED = RGBColor(152, 172, 202)
CYAN = RGBColor(78, 210, 255)
GREEN = RGBColor(165, 255, 101)
AMBER = RGBColor(255, 196, 87)
RED = RGBColor(255, 109, 109)
LINE = RGBColor(55, 88, 126)

FONT = "Noto Sans CJK KR"
MONO = "D2Coding"


def set_bg(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG


def add_line(slide, x1, y1, x2, y2, color=LINE, width=1):
    line = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    return line


def add_panel(slide, x, y, w, h, fill=PANEL, line=LINE, radius=True):
    # python-pptx는 CSS radius를 직접 지원하지 않아 rounded rectangle shape를 사용한다.
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(1)
    return shape


def add_textbox(slide, x, y, w, h, text="", size=24, color=TEXT, bold=False, align=PP_ALIGN.LEFT, font=FONT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    frame.margin_right = Inches(0.05)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.03)
    p = frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_title(slide, eyebrow, title, subtitle=None):
    add_textbox(slide, 0.72, 0.38, 4.8, 0.28, eyebrow, 10.5, GREEN, True)
    add_textbox(slide, 0.69, 0.72, 10.7, 0.72, title, 30, TEXT, True)
    if subtitle:
        add_textbox(slide, 0.72, 1.42, 11.25, 0.4, subtitle, 12.5, MUTED)
    add_line(slide, 0.72, 1.92, 12.55, 1.92, LINE)


def add_badge(slide, x, y, text, color=CYAN, w=1.45):
    box = add_panel(slide, x, y, w, 0.36, RGBColor(12, 36, 65), color)
    frame = box.text_frame
    frame.clear()
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(10.5)
    run.font.bold = True
    run.font.color.rgb = color
    return box


def add_bullets(slide, x, y, w, h, items, size=14, color=TEXT, gap=0.07):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.08)
    frame.margin_right = Inches(0.08)
    frame.margin_top = Inches(0.04)
    frame.margin_bottom = Inches(0.04)
    for idx, item in enumerate(items):
        p = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        p.text = item
        p.level = 0
        p.space_after = Pt(gap * 72)
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.color.rgb = color
    return box


def add_number_card(slide, n, title, body, x, y, w=3.55, h=1.35, accent=CYAN):
    add_panel(slide, x, y, w, h, PANEL, accent)
    add_textbox(slide, x + 0.2, y + 0.15, 0.62, 0.28, f"{n:02d}", 13, accent, True)
    add_textbox(slide, x + 0.82, y + 0.14, w - 1.0, 0.3, title, 13.5, TEXT, True)
    add_textbox(slide, x + 0.2, y + 0.58, w - 0.4, h - 0.72, body, 11.2, MUTED)


def add_metric(slide, label, value, x, y, w=2.28, accent=GREEN):
    add_panel(slide, x, y, w, 0.96, RGBColor(10, 24, 45), accent)
    add_textbox(slide, x + 0.16, y + 0.13, w - 0.32, 0.24, label, 9.5, MUTED, True)
    add_textbox(slide, x + 0.16, y + 0.43, w - 0.32, 0.36, value, 16, accent, True)


def add_flow(slide, labels, y, x0=0.75, box_w=1.78, box_h=0.74):
    for i, label in enumerate(labels):
        x = x0 + i * (box_w + 0.36)
        add_panel(slide, x, y, box_w, box_h, PANEL_2, CYAN if i in (0, len(labels) - 1) else LINE)
        add_textbox(slide, x + 0.09, y + 0.2, box_w - 0.18, 0.3, label, 11.2, TEXT, True, PP_ALIGN.CENTER)
        if i < len(labels) - 1:
            add_line(slide, x + box_w + 0.05, y + box_h / 2, x + box_w + 0.31, y + box_h / 2, GREEN)


def add_table(slide, x, y, widths, row_h, headers, rows, size=10.4):
    colors = [CYAN, GREEN, AMBER, RED]
    for c, header in enumerate(headers):
        left = x + sum(widths[:c])
        add_panel(slide, left, y, widths[c], row_h, RGBColor(12, 36, 65), colors[c % len(colors)], False)
        add_textbox(slide, left + 0.07, y + 0.12, widths[c] - 0.14, row_h - 0.18, header, size, TEXT, True, PP_ALIGN.CENTER)
    for r, row in enumerate(rows):
        top = y + row_h + 0.05 + r * (row_h + 0.05)
        for c, val in enumerate(row):
            left = x + sum(widths[:c])
            add_panel(slide, left, top, widths[c], row_h, PANEL_3, LINE, False)
            add_textbox(
                slide,
                left + 0.08,
                top + 0.1,
                widths[c] - 0.16,
                row_h - 0.12,
                val,
                size,
                TEXT if c == 0 else MUTED,
                c == 0,
                PP_ALIGN.CENTER if c == 0 else PP_ALIGN.LEFT,
            )


def add_code(slide, x, y, w, h, lines, size=10.5):
    add_panel(slide, x, y, w, h, RGBColor(4, 13, 27), CYAN, False)
    add_textbox(slide, x + 0.18, y + 0.18, w - 0.36, h - 0.34, "\n".join(lines), size, TEXT, False, font=MONO)


def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_badge(slide, 0.82, 0.65, "개인과제", GREEN)
    add_badge(slide, 2.4, 0.65, "Pinecone", CYAN)
    add_badge(slide, 3.98, 0.65, "gpt-4.1-mini", AMBER, 1.65)
    add_textbox(slide, 0.78, 1.35, 9.7, 1.25, "Feedback Memory RAG\nfor Coding Agents", 38, TEXT, True)
    add_textbox(
        slide,
        0.84,
        3.12,
        10.85,
        0.8,
        "사용자가 1-5점으로 평가한 코딩 작업 로그를 Pinecone에 저장하고,\n새 작업에서 관련 기억을 검색해 출처가 있는 답변과 더 일관된 산출물을 만든다.",
        16,
        MUTED,
    )
    add_flow(slide, ["요청", "검색", "컨텍스트", "생성", "Sources", "점수 저장"], 5.62, 0.85, 1.72)


def slide_rubric_map(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "00 RUBRIC MAP", "평가 기준을 발표 구조에 직접 반영")
    rows = [
        ("소스코드 45", "인덱스/적재, namespace, lifecycle, RAG 3단계, 확장 기능, 코드 품질"),
        ("데모 20", "stats, upsert, update/delete, fetch/query, RAG chatbot, RAG vs Vanilla"),
        ("보고서 35", "배경 지식, 설계 다이어그램, 구현 근거, 5쌍 비교, 한계/개선"),
    ]
    for i, (head, body) in enumerate(rows):
        add_number_card(slide, i + 1, head, body, 0.95 + i * 4.08, 2.55, 3.55, 1.5, [GREEN, CYAN, AMBER][i])
    add_panel(slide, 1.0, 5.0, 11.35, 1.25, PANEL, LINE)
    add_textbox(
        slide,
        1.3,
        5.28,
        10.75,
        0.45,
        "따라서 PPT는 아이디어 소개보다 과제 필수 조건을 증빙하는 흐름으로 구성한다.",
        18,
        TEXT,
        True,
        PP_ALIGN.CENTER,
    )


def slide_problem(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "01 PROBLEM", "순수 LLM과 기존 코딩 에이전트의 한계")
    add_panel(slide, 0.85, 2.35, 5.55, 3.55, RGBColor(18, 25, 48), RED)
    add_textbox(slide, 1.18, 2.68, 4.85, 0.34, "문제 정의", 17, RED, True)
    add_bullets(
        slide,
        1.18,
        3.18,
        4.8,
        1.92,
        [
            "순수 LLM은 그럴듯하지만 근거 없는 답변을 만들 수 있다.",
            "세션이 바뀌면 이전 작업물과 사용자 선호를 기억하지 못한다.",
            "같은 요청에서도 디자인, 구조, 구현 방식이 흔들린다.",
        ],
        15,
    )
    add_panel(slide, 6.9, 2.35, 5.55, 3.55, RGBColor(16, 38, 54), GREEN)
    add_textbox(slide, 7.23, 2.68, 4.85, 0.34, "도메인 선택 이유", 17, GREEN, True)
    add_bullets(
        slide,
        7.23,
        3.18,
        4.8,
        1.92,
        [
            "사용자 피드백은 일반 LLM이 알 수 없는 개인화 정보다.",
            "작업 로그는 출처 추적이 가능해야 재현성과 설명력이 생긴다.",
            "통제된 자율화 에이전트를 만드는 RAG 활용 사례가 된다.",
        ],
        15,
    )


def slide_solution(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "02 IDEA", "1-5점 피드백을 RAG 기억으로 전환")
    add_textbox(
        slide,
        0.9,
        2.22,
        11.55,
        0.68,
        "좋았던 작업의 결과 요약, 구현 로직, 디자인 선택, 점수를 함께 저장하고 다음 작업의 근거로 검색한다.",
        22,
        TEXT,
        True,
        PP_ALIGN.CENTER,
    )
    add_flow(slide, ["작업 결과", "사용자 점수", "LLM 요약", "Pinecone 저장", "유사 요청 검색", "에이전트 주입"], 3.9, 0.42, 1.78)
    add_number_card(slide, 1, "점수의 의미", "1-5점은 사용자가 해당 산출물을 얼마나 만족했는지 나타내는 선호 신호", 0.85, 5.45, 3.75, 1.15, GREEN)
    add_number_card(slide, 2, "검색 기준", "현재 요청 임베딩과 저장된 로그 임베딩을 cosine 유사도로 비교", 4.8, 5.45, 3.75, 1.15, CYAN)
    add_number_card(slide, 3, "출처 추적", "답변의 Sources는 LLM 생성물이 아니라 Pinecone metadata에서 온 값만 사용", 8.75, 5.45, 3.75, 1.15, AMBER)


def slide_architecture(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "03 ARCHITECTURE", "데이터 적재와 질의 시점 RAG 흐름")
    add_textbox(slide, 0.85, 2.28, 5.45, 0.28, "데이터 적재 파이프라인", 15.5, GREEN, True)
    add_flow(slide, ["JSONL 로그", "청크/텍스트", "임베딩", "batch upsert", "Pinecone"], 2.82, 0.85, 1.82)
    add_textbox(slide, 0.85, 4.15, 5.45, 0.28, "질의 시점 RAG 파이프라인", 15.5, CYAN, True)
    add_flow(slide, ["질문", "namespace", "retrieve", "augment", "generate", "sources"], 4.72, 0.85, 1.58)
    add_panel(slide, 8.9, 2.35, 3.45, 3.7, PANEL, AMBER)
    add_textbox(slide, 9.18, 2.72, 2.9, 0.32, "핵심 분리", 17, AMBER, True)
    add_bullets(slide, 9.18, 3.22, 2.75, 1.75, ["DB 로직", "텍스트 포맷팅", "AI 생성 로직", "UI/CLI wrapper"], 14, MUTED)


def slide_index_design(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "04 INDEX DESIGN", "Pinecone 인덱스 설계와 선택 근거")
    add_metric(slide, "Embedding", "text-embedding-3-small", 0.8, 2.25, 2.65, CYAN)
    add_metric(slide, "dimension", "1536", 3.72, 2.25, 1.65, GREEN)
    add_metric(slide, "Metric", "cosine", 5.65, 2.25, 1.65, AMBER)
    add_metric(slide, "Chat", "gpt-4.1-mini", 7.58, 2.25, 2.05, CYAN)
    add_metric(slide, "Temp.", "0", 9.9, 2.25, 1.2, GREEN)
    add_metric(slide, "Batch", "100", 11.38, 2.25, 1.05, AMBER)
    rows = [
        ("Cosine", "벡터 방향으로 의미 유사도를 비교", "OpenAI 텍스트 임베딩 검색에 적합해 선택"),
        ("Euclidean", "벡터 간 절대 거리 비교", "의미 방향보다 크기/거리 차이에 민감할 수 있음"),
        ("Dot product", "방향과 크기를 함께 반영", "정규화 조건이 약하면 norm 큰 벡터가 유리해질 수 있음"),
    ]
    add_table(slide, 0.85, 3.75, [2.0, 4.05, 5.45], 0.72, ["Metric", "의미", "본 프로젝트 판단"], rows, 11)


def slide_dataset(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "05 DATASET", "300개 이상 문서 청크와 멱등 적재")
    add_panel(slide, 0.85, 2.25, 5.4, 3.95, PANEL, GREEN)
    add_textbox(slide, 1.15, 2.58, 4.8, 0.32, "데이터 구성", 17, GREEN, True)
    add_bullets(
        slide,
        1.15,
        3.08,
        4.85,
        2.15,
        [
            "가상 코딩 에이전트 작업 로그 300개 이상",
            "5개 namespace x 기본 60개 로그",
            "작업 로그는 짧아 각 로그를 하나의 검색 가능한 청크로 사용",
            "데모 과정에서 사용자가 저장한 추가 메모리도 같은 구조로 누적",
        ],
        14.5,
    )
    add_panel(slide, 6.8, 2.25, 5.65, 3.95, PANEL, CYAN)
    add_textbox(slide, 7.1, 2.58, 5.05, 0.32, "적재 방식", 17, CYAN, True)
    add_bullets(
        slide,
        7.1,
        3.08,
        4.95,
        2.15,
        [
            "stable id: frontend-0001 같은 고정 ID 사용",
            "upsert 기반이라 재실행해도 중복 대신 갱신",
            "100개 단위 batch upsert로 네트워크 호출 효율화",
            "API key는 .env에 두고 제출물에는 포함하지 않음",
        ],
        14.5,
    )


def slide_stats_evidence(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "05-1 STATS EVIDENCE", "Pinecone describe_index_stats 실제 확인")
    add_panel(slide, 0.85, 2.25, 4.0, 3.95, PANEL, GREEN)
    add_textbox(slide, 1.15, 2.58, 3.35, 0.32, "현재 저장소 상태", 17, GREEN, True)
    add_bullets(
        slide,
        1.15,
        3.08,
        3.35,
        1.85,
        [
            "dimension: 1536",
            "metric: cosine",
            "total_vector_count: 306",
            "namespace_count: 6",
        ],
        14.5,
    )
    add_textbox(slide, 1.15, 5.36, 3.35, 0.42, "기본 과제 데이터 300개 + frontend 데모 메모리 5개 + lifecycle 데모 1개", 11.3, AMBER, True)
    rows = [
        ("frontend", "65"),
        ("backend", "60"),
        ("debugging", "60"),
        ("planning", "60"),
        ("ai_modeling", "60"),
        ("demo_lifecycle", "1"),
    ]
    add_table(slide, 5.35, 2.25, [3.1, 2.0], 0.5, ["Namespace", "Vector Count"], rows, 10.3)


def slide_namespaces(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "06 NAMESPACE", "단일 인덱스 안에서 5개 작업 도메인 분리")
    rows = [
        ("frontend", "UI, HTML/CSS, 디자인, 반응형 웹", "카페/제품/할 일 웹앱"),
        ("backend", "API, CRUD, DB, 인증, 서비스 계층", "피드백 저장 API"),
        ("debugging", "오류, 테스트 실패, 로그 분석", "pytest 실패 진단"),
        ("planning", "PRD, 보고서, 일정, 발표 계획", "PPT/보고서 목차"),
        ("ai_modeling", "ML/DL/RAG, 검색 설정, 실험", "top_k와 검색 품질"),
    ]
    add_table(slide, 0.75, 2.25, [2.05, 5.0, 4.8], 0.58, ["Namespace", "분리 의도", "예시"], rows, 10.2)
    add_panel(slide, 1.05, 6.4, 11.1, 0.52, RGBColor(6, 20, 38), AMBER)
    add_textbox(slide, 1.22, 6.53, 10.75, 0.22, "사용자가 명시하지 않으면 요청 문장의 단서로 namespace를 자동 선택하고, UI에서는 직접 선택도 가능하다.", 11.5, TEXT, True, PP_ALIGN.CENTER)


def slide_metadata(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "07 METADATA", "출처 추적을 위한 저장 스키마")
    add_code(
        slide,
        0.85,
        2.28,
        5.65,
        3.85,
        [
            "{",
            "  id: frontend-2026-05-17-cd331aa7,",
            "  namespace: frontend,",
            "  text: 작업 요약 + 구현 특징 + 피드백,",
            "  title: 카페 랜딩 페이지 메모리,",
            "  url: memory://frontend/...,",
            "  user_score: 5,",
            "  framework/style/task_kind: ...",
            "}",
        ],
        10.3,
    )
    add_panel(slide, 7.0, 2.28, 5.3, 3.85, PANEL, GREEN)
    add_textbox(slide, 7.3, 2.62, 4.7, 0.3, "필수 metadata 충족", 17, GREEN, True)
    add_bullets(
        slide,
        7.3,
        3.12,
        4.55,
        1.9,
        [
            "text: 검색 컨텍스트와 답변 근거",
            "title: Sources에 표시할 문서명",
            "url: 실제 URL 또는 출처 식별자",
            "user_score: 고평점 메모리 우선 검색/필터",
        ],
        14,
    )
    add_textbox(slide, 7.3, 5.38, 4.55, 0.34, "LLM이 가짜 출처를 만들지 않도록 Sources는 코드가 metadata에서만 조립한다.", 12.2, AMBER, True)


def slide_rag_modules(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "08 RAG MODULES", "Retrieve → Augment → Generate 책임 분리")
    rows = [
        ("retrieve()", "질문 임베딩, Pinecone query, include_metadata=True, docs/sources 분리", "rag/retrieve.py"),
        ("prompt_with_context_builder()", "검색 로그를 구분자로 결합하고 근거 기반 답변 지시", "rag/prompt.py"),
        ("question_answering()", "gpt-4.1-mini temperature=0 호출, Sources 자동 첨부", "rag/generate.py"),
    ]
    add_table(slide, 0.75, 2.35, [2.45, 6.2, 3.15], 0.82, ["함수", "책임", "파일"], rows, 10.6)
    add_panel(slide, 1.0, 6.05, 11.2, 0.7, PANEL, CYAN)
    add_textbox(slide, 1.22, 6.24, 10.75, 0.24, "이 구조는 과제 요구인 DB 로직 / 텍스트 포맷팅 / AI 로직 분리를 그대로 코드에 반영한다.", 12.2, TEXT, True, PP_ALIGN.CENTER)


def slide_lifecycle(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "09 LIFECYCLE", "Update/Delete/Fetch/Query를 코드와 UI에서 시연")
    add_number_card(slide, 1, "Update", "index.update()로 특정 ID의 user_score, feedback_reason 같은 metadata 갱신", 0.85, 2.28, 3.72, 1.45, GREEN)
    add_number_card(slide, 2, "Delete by ID", "index.delete(ids=[...])로 정확한 벡터 1개 삭제", 4.82, 2.28, 3.72, 1.45, RED)
    add_number_card(slide, 3, "Delete by Filter", "filter={...} 조건으로 낮은 점수나 특정 속성 레코드 삭제", 8.78, 2.28, 3.72, 1.45, AMBER)
    add_number_card(slide, 4, "Delete Namespace", "delete_all=True로 demo_lifecycle namespace 전체 삭제", 0.85, 4.15, 3.72, 1.45, RED)
    add_number_card(slide, 5, "Fetch", "ID를 알고 있을 때 metadata를 직접 조회해 저장 상태를 증빙", 4.82, 4.15, 3.72, 1.45, CYAN)
    add_number_card(slide, 6, "Query", "요청 임베딩으로 의미적으로 가까운 기억을 검색하고 score/RU를 확인", 8.78, 4.15, 3.72, 1.45, GREEN)
    add_textbox(slide, 1.02, 6.45, 11.1, 0.26, "삭제 시연은 과제 데이터 보호를 위해 demo_lifecycle namespace에서만 수행한다.", 11.5, MUTED, False, PP_ALIGN.CENTER)


def slide_upsert_evidence(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "09-1 UPSERT EVIDENCE", "batch upsert와 멱등 적재 코드 증거")
    add_code(
        slide,
        0.82,
        2.2,
        5.95,
        3.9,
        [
            "def upsert_grouped_vectors(index, grouped_vectors):",
            "    total = 0",
            "    for namespace, vectors in grouped_vectors.items():",
            "        for batch in batch_items(list(vectors), BATCH_SIZE):",
            "            index.upsert(vectors=batch, namespace=namespace)",
            "            total += len(batch)",
            "    return total",
            "",
            "BATCH_SIZE = 100",
        ],
        9.8,
    )
    add_panel(slide, 7.2, 2.2, 4.9, 3.9, PANEL, GREEN)
    add_textbox(slide, 7.5, 2.55, 4.3, 0.3, "증빙 포인트", 17, GREEN, True)
    add_bullets(
        slide,
        7.5,
        3.08,
        4.25,
        1.9,
        [
            "namespace별로 분리해 upsert",
            "100개 단위 batch 처리",
            "stable ID라 재실행 시 중복이 아니라 갱신",
            "실행 결과: Upserted 300 vectors",
        ],
        14,
    )


def slide_fetch_query_evidence(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "09-2 FETCH VS QUERY", "같은 demo_lifecycle 데이터의 조회 방식 비교")
    rows = [
        ("Fetch", "ID 직접 조회", "0.4253s", "vector 반환=True", "이번 응답은 RU 미표시"),
        ("Query", "임베딩 의미 검색", "0.2967s", "top id=demo-lifecycle-0001, score=0.9991", "read_units=1"),
    ]
    add_table(slide, 0.55, 2.35, [1.55, 2.25, 1.55, 4.1, 2.0], 0.72, ["방식", "목적", "속도", "결과", "비용"], rows, 9.4)
    add_panel(slide, 0.9, 5.15, 11.45, 0.9, PANEL, AMBER)
    add_textbox(
        slide,
        1.18,
        5.42,
        10.9,
        0.3,
        "Fetch는 저장된 레코드 확인용, Query는 사용자 요청과 의미적으로 가까운 메모리 검색용이다.",
        14,
        TEXT,
        True,
        PP_ALIGN.CENTER,
    )


def slide_extensions(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "10 EXTENSIONS", "필수 외 확장 기능 3개 이상")
    add_number_card(slide, 1, "Streamlit UI", "저장소 보기, 답변 비교, 수명주기 시연 탭 제공", 0.85, 2.35, 3.7, 1.45, GREEN)
    add_number_card(slide, 2, "Metadata Filter", "user_score($gte), framework($eq), task_kind($in), created_at 필터 지원", 4.85, 2.35, 3.7, 1.45, CYAN)
    add_number_card(slide, 3, "top_k Experiment", "top_k=1/3/5/10에서 출처 수와 답변 차이 비교", 8.85, 2.35, 3.7, 1.45, AMBER)
    add_number_card(slide, 4, "RU Monitoring", "Pinecone 응답 usage/read_units가 있으면 fetch/query 비교에 표시", 0.85, 4.35, 3.7, 1.45, CYAN)
    add_number_card(slide, 5, "CLI/Plugin", "feedback-memory와 Codex plugin wrapper로 작업 흐름에 통합", 4.85, 4.35, 3.7, 1.45, GREEN)
    add_number_card(slide, 6, "Source Preview", "RAG 답변 아래 검색된 소스 요약을 함께 표시", 8.85, 4.35, 3.7, 1.45, AMBER)


def slide_demo_ui(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "11 DEMO UI", "Streamlit에서 평가 항목을 한 화면씩 증빙")
    add_panel(slide, 0.85, 2.28, 3.72, 3.8, PANEL, GREEN)
    add_textbox(slide, 1.15, 2.62, 3.1, 0.3, "저장소 보기", 16, GREEN, True)
    add_bullets(slide, 1.15, 3.08, 3.05, 1.8, ["namespace별 로그 수", "Pinecone stats", "ID fetch", "metadata 확인"], 13.5, MUTED)
    add_panel(slide, 4.82, 2.28, 3.72, 3.8, PANEL, CYAN)
    add_textbox(slide, 5.12, 2.62, 3.1, 0.3, "답변 비교", 16, CYAN, True)
    add_bullets(slide, 5.12, 3.08, 3.05, 1.8, ["동일 질문 입력", "RAG vs Vanilla", "Sources", "Source preview"], 13.5, MUTED)
    add_panel(slide, 8.78, 2.28, 3.72, 3.8, PANEL, AMBER)
    add_textbox(slide, 9.08, 2.62, 3.1, 0.3, "수명주기 시연", 16, AMBER, True)
    add_bullets(slide, 9.08, 3.08, 3.05, 1.8, ["update 실행", "fetch/query 비교", "3가지 delete", "demo namespace 보호"], 13.5, MUTED)
    add_textbox(slide, 1.05, 6.48, 11.0, 0.25, "시연 URL 예시: http://222.116.135.238:8501", 11.5, MUTED, False, PP_ALIGN.CENTER)


def slide_rag_vs_vanilla(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "12 RAG VS VANILLA", "동일 질문 5쌍 실제 비교 결과 요약")
    rows = [
        ("frontend", "할 일 웹앱", "5개 source, 상태 분리/필터/반응형 반영", "단일 HTML 코드 생성"),
        ("backend", "CRUD API", "서비스 함수/스키마 분리 근거 제시", "Express 메모리 예제"),
        ("debugging", "pytest 실패", "재현 조건과 로그 지점 축소 권장", "정보 요청 중심"),
        ("planning", "PRD 작성", "위험 변경을 뒤로 미루는 계획 근거", "일반 PRD 템플릿"),
        ("ai_modeling", "PyTorch 루프", "관련 로그 부족을 인정하고 재현성 원칙만 반영", "일반 학습 루프 코드"),
    ]
    add_table(slide, 0.52, 2.15, [1.45, 2.35, 3.35, 3.35], 0.55, ["분야", "질문", "RAG", "Vanilla"], rows, 8.6)
    add_textbox(slide, 0.9, 6.55, 11.4, 0.24, "ai_modeling 사례처럼 검색 근거가 약한 실패/부분 성공도 보고서에 정직하게 포함한다.", 11.2, AMBER, True, PP_ALIGN.CENTER)


def slide_cafe_demo(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "13 DESIGN DEMO", "카페 광고 페이지 시연에서 보여줄 증거")
    add_panel(slide, 0.85, 2.28, 5.55, 3.9, PANEL, GREEN)
    add_textbox(slide, 1.15, 2.62, 4.9, 0.3, "저장된 고평점 메모리", 16, GREEN, True)
    add_bullets(
        slide,
        1.15,
        3.06,
        4.9,
        2.1,
        [
            "prompt: 간단한 카페 랜딩 페이지 만들어줘",
            "score: 5",
            "summary: 실제 커피 사진 hero, 어두운 올리브 오버레이, serif 브랜드명, 크림/올리브/골드 팔레트, 메뉴 카드, 방문 안내",
        ],
        12.4,
    )
    add_panel(slide, 6.9, 2.28, 5.55, 3.9, PANEL, CYAN)
    add_textbox(slide, 7.2, 2.62, 4.9, 0.3, "비교 방식", 16, CYAN, True)
    add_bullets(
        slide,
        7.2,
        3.06,
        4.9,
        2.1,
        [
            "두 세션에 동일 프롬프트를 입력",
            "RAG 세션은 memory context를 먼저 검색",
            "Vanilla 세션은 검색 없이 실행",
            "디자인 톤과 구성 재현성을 시각적으로 비교",
        ],
        13.5,
    )


def slide_lifecycle_code(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "14 CODE EVIDENCE", "수명주기와 Fetch/Query 차이를 보여주는 코드")
    add_code(
        slide,
        0.78,
        2.25,
        5.85,
        3.95,
        [
            "index.update(",
            "  id=DEMO_VECTOR_ID,",
            "  namespace='demo_lifecycle',",
            "  set_metadata={'user_score': 5}",
            ")",
            "",
            "index.delete(ids=[DEMO_VECTOR_ID], namespace=ns)",
            "index.delete(filter={'user_score': {'$lt': 2}}, namespace=ns)",
            "index.delete(delete_all=True, namespace=ns)",
        ],
        9.8,
    )
    add_code(
        slide,
        6.95,
        2.25,
        5.55,
        3.95,
        [
            "fetch_result = index.fetch(",
            "  ids=[DEMO_VECTOR_ID], namespace=ns",
            ")",
            "",
            "query_result = index.query(",
            "  vector=embed(query), top_k=1,",
            "  namespace=ns, include_metadata=True",
            ")",
            "# query는 score/read_units 확인 가능",
        ],
        9.8,
    )


def slide_demo_script(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "15 VIDEO SCRIPT", "4-6분 데모 영상 구성")
    rows = [
        ("0:00-0:30", "문제/도메인", "왜 피드백 로그가 RAG에 적합한지 설명"),
        ("0:30-1:30", "Namespace/Stats", "5개 본 과제 namespace + demo_lifecycle, 300+ 벡터 상태 확인"),
        ("1:30-2:30", "Lifecycle", "batch upsert, update, delete 3종, fetch/query 시연"),
        ("2:30-4:20", "RAG Chatbot", "retrieve→augment→generate와 Sources 표시"),
        ("4:20-5:20", "RAG vs Vanilla", "동일 질문 비교와 환각/출처 차이 강조"),
        ("5:20-6:00", "확장/한계", "UI, filter, top_k, RU와 향후 개선"),
    ]
    add_table(slide, 0.7, 2.2, [1.7, 2.4, 7.65], 0.52, ["시간", "장면", "핵심 멘트"], rows, 9.1)


def slide_report(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "16 REPORT CHECK", "보고서 35점 항목을 채우는 방식")
    add_number_card(slide, 1, "배경/설계 12점", "인덱스, namespace, RU, metric 3종, RAG 3단계, 적재/질의 다이어그램", 0.85, 2.25, 3.72, 1.65, GREEN)
    add_number_card(slide, 2, "구현 상세 8점", "청킹, batch size, top_k, temperature, 함수 책임 경계, update/delete", 4.82, 2.25, 3.72, 1.65, CYAN)
    add_number_card(slide, 3, "비교 분석 10점", "5쌍 이상 표, 출처/정확도/환각 분석, 검색 실패 사례 고찰", 8.78, 2.25, 3.72, 1.65, AMBER)
    add_number_card(slide, 4, "형식 5점", "5-7페이지, 표/다이어그램/참고, AI 도구 사용 내역, 보안 확인", 2.8, 4.55, 3.72, 1.45, GREEN)
    add_number_card(slide, 5, "증거 자료", "stats 캡처, lifecycle 실행 결과, top_k 표, Streamlit 화면, Sources 캡처", 6.85, 4.55, 3.72, 1.45, CYAN)


def slide_limits(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_title(slide, "17 LIMITS", "한계와 향후 개선 계획")
    rows = [
        ("검색 실패", "잘못된 namespace/top_k면 답변 품질도 낮아짐", "multi-namespace search와 reranking 추가"),
        ("점수 정보 압축", "1-5점만으로 선호 이유를 완전히 알 수 없음", "좋았던 점/아쉬운 점을 구조화 저장"),
        ("과한 기억 주입", "현재 요청보다 과거 스타일을 우선할 위험", "현재 요청 우선 prompt policy 적용"),
        ("가상 데이터", "실제 장기 사용자 선호 분포와 차이", "실사용 로그 기반 장기 평가"),
        ("비용/운영", "top_k 증가 시 컨텍스트와 RU 비용 증가", "RU 로깅과 비용 기준 자동 조절"),
    ]
    add_table(slide, 0.68, 2.2, [1.8, 4.25, 5.55], 0.58, ["한계", "이유", "개선 계획"], rows, 9.5)


def slide_close(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide)
    add_textbox(slide, 0.9, 0.78, 5.2, 0.35, "CONCLUSION", 14, GREEN, True)
    add_textbox(slide, 0.85, 1.32, 10.5, 1.2, "RAG는 코딩 에이전트의\n기억이자 행동 규제 장치가 될 수 있다", 36, TEXT, True)
    add_textbox(
        slide,
        0.9,
        3.05,
        10.8,
        0.7,
        "과거 고평점 작업을 검색해 현재 요청에 주입하면,\n세션이 바뀌어도 더 근거 있고 일관된 산출물을 만들 수 있다.",
        18,
        MUTED,
    )
    add_flow(slide, ["사용자 평가", "피드백 메모리", "근거 검색", "출처 표시", "일관된 결과"], 5.45, 0.85, 2.0)


def build():
    prs = Presentation()
    prs.slide_width = WIDE_WIDTH
    prs.slide_height = WIDE_HEIGHT
    slide_title(prs)
    slide_rubric_map(prs)
    slide_problem(prs)
    slide_solution(prs)
    slide_architecture(prs)
    slide_index_design(prs)
    slide_dataset(prs)
    slide_stats_evidence(prs)
    slide_namespaces(prs)
    slide_metadata(prs)
    slide_rag_modules(prs)
    slide_lifecycle(prs)
    slide_upsert_evidence(prs)
    slide_fetch_query_evidence(prs)
    slide_extensions(prs)
    slide_demo_ui(prs)
    slide_rag_vs_vanilla(prs)
    slide_cafe_demo(prs)
    slide_lifecycle_code(prs)
    slide_demo_script(prs)
    slide_report(prs)
    slide_limits(prs)
    slide_close(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
