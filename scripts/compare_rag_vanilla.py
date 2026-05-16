from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # repo root에서 PYTHONPATH 없이 실행해도 src 패키지를 찾을 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.compare import format_comparison_markdown, run_comparison
from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL
from feedback_rag.namespace import choose_namespace
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index


PROMPTS = [
    "간단한 할 일 관리 웹앱을 만들어줘",
    "사용자 CRUD API를 만들어줘",
    "pytest 실패 원인을 분석하고 고쳐줘",
    "새 기능 PRD를 작성해줘",
    "PyTorch 학습 루프를 만들어줘",
]


def main() -> None:
    settings = load_settings()

    from openai import OpenAI

    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    pinecone_index = get_index(pinecone_client, settings)

    output_dir = REPO_ROOT / "outputs" / "comparisons"
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, prompt in enumerate(PROMPTS, start=1):
        # 비교용 문장은 네임스페이스 키워드가 명확해 자동 라우팅 결과를 그대로 사용합니다.
        namespace = choose_namespace(prompt)
        result = run_comparison(
            prompt,
            namespace,
            top_k=5,
            openai_client=openai_client,
            pinecone_index=pinecone_index,
            chat_model=CHAT_MODEL,
            min_score=4,
        )
        output_path = output_dir / f"comparison_{index:02d}_{namespace}.md"
        output_path.write_text(format_comparison_markdown(result), encoding="utf-8")
        print(output_path)


if __name__ == "__main__":
    main()
