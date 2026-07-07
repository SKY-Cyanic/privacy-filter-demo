import os
import re
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import List

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    load_dotenv = None

# 현재 파이썬 파일이 있는 폴더를 기준으로 .env를 찾음
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# VS Code 터미널 설정과 상관없이 코드가 직접 .env를 읽음
if load_dotenv is not None:
    load_dotenv(dotenv_path=ENV_PATH)
elif ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def configure_huggingface_env() -> str | None:
    """
    .env에 적힌 Hugging Face 토큰 이름이 달라도 라이브러리가 읽는 표준 이름으로 맞춤.
    """
    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
        or os.getenv("HF_API_KEY")
    )

    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGINGFACE_HUB_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if os.getenv("HF_HUB_DISABLE_XET") != "1":
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if importlib.util.find_spec("hf_transfer") is not None:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    return token

# Hugging Face 인증/다운로드 가속 설정
HF_TOKEN = configure_huggingface_env()

import torch
from huggingface_hub import snapshot_download
from transformers import pipeline


MODEL_ID = "openai/privacy-filter"
LOCAL_MODEL_DIR = str(BASE_DIR / "models" / "openai-privacy-filter")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    source: str
    score: float = 1.0


LABEL_TO_MASK = {
    "private_person": "[NAME]",
    "private_phone": "[PHONE]",
    "private_email": "[EMAIL]",
    "private_address": "[ADDRESS]",
    "private_date": "[DATE]",
    "private_url": "[URL]",
    "account_number": "[ACCOUNT]",
    "secret": "[SECRET]",
}


# 한국어 샘플에서 안정적으로 보이도록 보조 필터 추가
REGEX_RULES = [
    (
        "private_email",
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    ),
    (
        "private_phone",
        r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}",
    ),
    (
        "private_address",
        r"(서울특별시|서울시|부산광역시|부산시|대구광역시|대구시|인천광역시|인천시|광주광역시|광주시|대전광역시|대전시|울산광역시|울산시|세종특별자치시|세종시|경기도|강원도|충청북도|충북|충청남도|충남|전라북도|전북|전라남도|전남|경상북도|경북|경상남도|경남|제주특별자치도|제주도)[가-힣0-9\s\-로길동읍면구시군]{2,50}",
    ),
    (
        "private_person_context",
        r"(?:제\s*이름은|이름은|저는|학생\s*이름은|이름:)\s*([가-힣]{2,4}?)(?=(?:이고|이며|입니다|이에요|예요|[,\s.]|$))",
    ),
]


def get_device() -> str:
    """
    맥북이면 MPS 사용, 아니면 CUDA, 둘 다 없으면 CPU 사용.
    """
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_files_exist(local_dir: str) -> bool:
    """
    로컬 모델 폴더가 이미 받아져 있는지 간단 확인.
    """
    path = Path(local_dir)
    if not path.exists():
        return False

    has_config = (path / "config.json").exists()
    has_tokenizer = any(
        (path / name).exists()
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "vocab.txt",
            "sentencepiece.bpe.model",
            "spiece.model",
        ]
    )
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("*.bin"))

    return has_config and has_tokenizer and has_weights


def prepare_model() -> str:
    hf_token = configure_huggingface_env()

    print(f"[INFO] .env path: {ENV_PATH}")
    print(f"[INFO] .env exists: {ENV_PATH.exists()}")
    print(f"[INFO] HF_TOKEN loaded: {bool(hf_token)}")
    print(f"[INFO] model id: {MODEL_ID}")
    print(f"[INFO] local model dir: {LOCAL_MODEL_DIR}")

    if model_files_exist(LOCAL_MODEL_DIR):
        print("[INFO] local model already exists. skip download.")
        return LOCAL_MODEL_DIR

    print("[INFO] local model not found. downloading from Hugging Face...")

    model_path = snapshot_download(
        repo_id=MODEL_ID,
        local_dir=LOCAL_MODEL_DIR,
        token=hf_token if hf_token else None,
        local_files_only=False,
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.model",
            "*.safetensors",
            "*.bin",
            "README.md",
        ],
        ignore_patterns=[
            "original/*",
        ],
    )

    print(f"[INFO] model ready: {model_path}")
    return model_path


def load_privacy_filter():
    """
    privacy-filter 모델을 로컬에서 로드.
    """
    device_name = get_device()
    model_path = prepare_model()

    print(f"[INFO] device: {device_name}")
    print(f"[INFO] loading local model from: {model_path}")

    try:
        classifier = pipeline(
            task="token-classification",
            model=model_path,
            tokenizer=model_path,
            aggregation_strategy="simple",
            device=torch.device(device_name),
        )
        return classifier

    except Exception as e:
        print("[WARN] model loading failed on selected device.")
        print(f"[WARN] error: {e}")
        print("[INFO] retrying on CPU...")

        classifier = pipeline(
            task="token-classification",
            model=model_path,
            tokenizer=model_path,
            aggregation_strategy="simple",
            device=-1,
        )
        return classifier


def normalize_label(raw_label: str) -> str:
    """
    BIO 태그가 붙은 라벨을 일반 라벨로 정리.
    예: B-private_email -> private_email
    """
    label = raw_label.strip()

    for prefix in ["B-", "I-", "E-", "S-"]:
        if label.startswith(prefix):
            label = label[len(prefix):]

    return label


def detect_with_model(classifier, text: str) -> List[Span]:
    """
    openai/privacy-filter 모델로 개인정보 후보 탐지.
    """
    outputs = classifier(text)
    spans: List[Span] = []

    for item in outputs:
        raw_label = item.get("entity_group") or item.get("entity") or ""
        label = normalize_label(raw_label)

        start = item.get("start")
        end = item.get("end")

        if start is None or end is None:
            continue

        if label not in LABEL_TO_MASK:
            continue

        spans.append(
            Span(
                start=int(start),
                end=int(end),
                label=label,
                source="model",
                score=float(item.get("score", 0.0)),
            )
        )

    return spans


def detect_with_regex(text: str) -> List[Span]:
    """
    한국어 전화번호, 이메일, 주소, 이름 패턴 보완 탐지.
    """
    spans: List[Span] = []

    for label, pattern in REGEX_RULES:
        for match in re.finditer(pattern, text):
            if label == "private_person_context":
                start, end = match.span(1)
                final_label = "private_person"
            else:
                start, end = match.span()
                final_label = label

            spans.append(
                Span(
                    start=start,
                    end=end,
                    label=final_label,
                    source="regex",
                    score=1.0,
                )
            )

    return spans


def trim_span_boundaries(text: str, span: Span) -> Span | None:
    """
    모델이 span 앞뒤 공백을 같이 반환하는 경우 마스킹 범위를 텍스트에 맞게 정리.
    """
    start = span.start
    end = span.end

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    if start >= end:
        return None

    if start == span.start and end == span.end:
        return span

    return Span(
        start=start,
        end=end,
        label=span.label,
        source=span.source,
        score=span.score,
    )


def merge_overlapping_spans(spans: List[Span], text: str = "") -> List[Span]:
    """
    모델 탐지 결과와 정규표현식 탐지 결과가 겹칠 때 정리.
    더 긴 span을 우선하고, 길이가 비슷하면 model 탐지를 우선.
    """
    if not spans:
        return []

    if text:
        spans = [
            trimmed
            for span in spans
            if (trimmed := trim_span_boundaries(text, span)) is not None
        ]

    spans = sorted(
        spans,
        key=lambda s: (
            s.start,
            -(s.end - s.start),
            0 if s.source == "model" else 1,
        ),
    )

    merged: List[Span] = []

    for span in spans:
        if not merged:
            merged.append(span)
            continue

        last = merged[-1]

        if (
            text
            and span.label == last.label == "private_person"
            and span.start == last.end
        ):
            merged[-1] = Span(
                start=last.start,
                end=span.end,
                label=last.label,
                source="model" if "model" in {last.source, span.source} else last.source,
                score=max(last.score, span.score),
            )
            continue

        if span.start >= last.end:
            merged.append(span)
            continue

        last_len = last.end - last.start
        span_len = span.end - span.start

        if span_len > last_len:
            merged[-1] = span
        elif span_len == last_len and last.source != "model" and span.source == "model":
            merged[-1] = span

    return merged


def redact_text(text: str, spans: List[Span]) -> str:
    """
    탐지된 span을 뒤에서부터 마스킹.
    뒤에서부터 바꿔야 index가 밀리지 않음.
    """
    redacted = text

    for span in sorted(spans, key=lambda s: s.start, reverse=True):
        mask = LABEL_TO_MASK.get(span.label, "[PRIVATE]")
        redacted = redacted[:span.start] + mask + redacted[span.end:]

    return redacted


def filter_text(classifier, text: str) -> tuple[List[Span], str]:
    """
    입력 텍스트에서 개인정보 후보를 탐지하고 마스킹 결과를 반환.
    """
    model_spans = detect_with_model(classifier, text)
    regex_spans = detect_with_regex(text)
    merged_spans = merge_overlapping_spans(model_spans + regex_spans, text)
    redacted = redact_text(text, merged_spans)

    return merged_spans, redacted


def print_result(title: str, text: str, spans: List[Span], redacted: str):
    print("\n" + "=" * 90)
    print(f"[{title}] 원문")
    print(text)

    print("\n[탐지된 개인정보 후보]")
    if not spans:
        print("- 탐지된 개인정보 후보 없음")
    else:
        for span in spans:
            original = text[span.start:span.end]
            print(
                f"- {span.label:16s} | {span.source:5s} | "
                f"{span.start:3d}-{span.end:3d} | score={span.score:.4f} | {original}"
            )

    print("\n[마스킹 결과]")
    print(redacted)

    print("\n[클라우드 AI 전송 전 안전화된 입력]")
    print(redacted)


def run_demo(classifier):
    # 실제 개인정보 절대 사용 금지. 전부 가상 샘플.
    samples = [
        "제 이름은 김민준이고 서울특별시 동작구 상도로 12에 살고 있습니다. 전화번호는 010-1234-5678이고 이메일은 minjun@example.com입니다.",
        "학생 이름은 이서연이며 부산광역시 해운대구 우동에 거주합니다. 연락처는 01098765432입니다.",
        "My name is Alice Smith. My email is alice.smith@example.com and my phone number is 010-5555-7777.",
        "저는 박지훈입니다. 주소는 경기도 성남시 분당구 정자동이고, 연락 가능한 이메일은 jihun.park@testmail.com입니다.",
    ]

    for idx, text in enumerate(samples, start=1):
        merged_spans, redacted = filter_text(classifier, text)
        print_result(f"SAMPLE {idx}", text, merged_spans, redacted)


def run_interactive_filter(classifier):
    print("\n" + "=" * 90)
    print("[직접 입력 모드]")
    print("필터링할 텍스트를 입력하세요.")
    print("종료하려면 빈 줄, q, quit, exit 중 하나를 입력하세요.")

    count = 1
    while True:
        try:
            text = input("\n입력> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] 직접 입력 모드를 종료합니다.")
            break

        if not text or text.lower() in {"q", "quit", "exit"}:
            print("[INFO] 직접 입력 모드를 종료합니다.")
            break

        merged_spans, redacted = filter_text(classifier, text)
        print_result(f"USER INPUT {count}", text, merged_spans, redacted)
        count += 1


def main():
    classifier = load_privacy_filter()
    run_demo(classifier)
    run_interactive_filter(classifier)


if __name__ == "__main__":
    main()
