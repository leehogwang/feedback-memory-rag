# 제출 전 체크리스트

이 파일은 소스코드 외 제출물인 데모 영상과 최종 PDF 보고서를 만들 때 빠뜨리면 안 되는 항목을 정리한다.

## 1. 라이브 실행 준비

- `.env`에 실제 OpenAI/Pinecone API 키를 채운다.
- `python scripts/generate_sample_logs.py`로 `data/raw/coding_logs.jsonl`이 300줄인지 확인한다.
- `python scripts/init_index.py`로 Pinecone 인덱스를 준비한다.
- `python scripts/ingest_logs.py`로 300개 벡터를 적재한다.
- Pinecone 콘솔 또는 `describe_index_stats()` 출력으로 5개 namespace와 300개 벡터를 확인한다.

## 2. 데모 영상에 넣을 장면

- 프로젝트 목적과 도메인 설명.
- `frontend`, `backend`, `debugging`, `planning`, `ai_modeling` namespace 분리 확인.
- batch upsert 100개 단위 적재 설명.
- `python scripts/lifecycle_demo.py` 실행으로 update, fetch/query 비교, delete dry-run 확인.
- 실제 삭제 시연이 필요하면 `python scripts/lifecycle_demo.py --apply-deletes`를 `demo_lifecycle` namespace에서만 실행한다.
- `python scripts/compare_rag_vanilla.py` 실행 후 `outputs/comparisons/`의 5개 비교 결과를 보여준다.
- `python scripts/topk_experiment.py --run` 실행 후 `outputs/topk/topk_summary.csv`를 보여준다.
- `PYTHONPATH=src streamlit run ui/streamlit_app.py`로 UI에서 RAG/Vanilla와 Sources 분리 표시를 보여준다.

## 3. 최종 PDF 보고서에 채울 실제 증거

- `describe_index_stats()` 또는 Pinecone 콘솔 캡처.
- 300개 로그와 namespace별 60개 구조.
- Update/Delete/Fetch/Query 실행 결과.
- RAG vs Vanilla 5쌍 비교 표.
- `top_k=1/3/5/10` 실험 표: source_count, top_source_title/url/score, answer_length, status.
- RAG가 실패하거나 검색이 약한 사례가 있으면 정직하게 고찰에 포함한다.

## 4. 제출 전 보안 확인

```bash
git status --short
git ls-files | rg '^\\.env$|^\\.env\\.' || true
rg -n "sk-[A-Za-z0-9]|OPENAI_API_KEY=.*[A-Za-z0-9]{10}|PINECONE_API_KEY=.*[A-Za-z0-9]{10}" --glob '!*.pyc' .
```

- 실제 `.env`는 제출하지 않는다.
- `.env.example`의 값은 예시 placeholder만 유지한다.
