import logging
import time

from fastapi import HTTPException

from core.constants import (
    ESSAY_MIN_WORDS,
    ESSAY_MAX_WORDS,
    MAX_LENGTH,
    QUESTION_MIN_CHARS,
)
from inference import BandItInferenceEngine
from schemas.responses import ScoreResponse, Scores, Meta

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------

def validate_input(question: str, essay: str) -> None:
    """
    Runs all validation checks before the model is called.
    Raises HTTPException immediately on the first failure — short-circuits.

    Layers (in order):
        1. Whitespace check  — catches empty / blank inputs
        2. Question length   — must be meaningful enough for Task Response scoring
        3. Essay word count  — IELTS rules: minimum 50 words, we cap at 1200

    Pydantic already handled:
        - Missing fields (422 Unprocessable Entity)
        - Wrong types   (422 Unprocessable Entity)
    So we only check semantic rules here.

    Raises:
        HTTPException 400 with a code + message body on any failure.
    """

    # --- Layer 1: whitespace ---
    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail={"code": "EMPTY_INPUT", "message": "Question cannot be empty or whitespace-only."}
        )
    if not essay.strip():
        raise HTTPException(
            status_code=400,
            detail={"code": "EMPTY_INPUT", "message": "Essay cannot be empty or whitespace-only."}
        )

    # --- Layer 2: question length ---
    if len(question.strip()) <= QUESTION_MIN_CHARS:
        raise HTTPException(
            status_code=400,
            detail={
                "code":    "QUESTION_TOO_SHORT",
                "message": f"Question must be more than {QUESTION_MIN_CHARS} characters."
            }
        )

    # --- Layer 3: essay word count ---
    word_count = len(essay.split())

    if word_count < ESSAY_MIN_WORDS:
        raise HTTPException(
            status_code=400,
            detail={
                "code":    "ESSAY_TOO_SHORT",
                "message": f"Essay must be at least {ESSAY_MIN_WORDS} words. Received {word_count} words."
            }
        )

    if word_count > ESSAY_MAX_WORDS:
        raise HTTPException(
            status_code=400,
            detail={
                "code":    "ESSAY_TOO_LONG",
                "message": f"Essay must be at most {ESSAY_MAX_WORDS} words. Received {word_count} words."
            }
        )


# ------------------------------------------------------------------
# Check (runs on the event loop, BEFORE the score gate)
# ------------------------------------------------------------------

def check_input(question: str, essay: str) -> None:
    """
    Validates input and logs why it failed. Raises HTTPException 400.

    Cheap string checks only, so routers/scoring.py calls it on the event
    loop before the score gate: an invalid essay gets its 400 straight away
    and never takes a permit or a place in the line.
    """
    # Log WHY (the fixed error code, never the text): the middleware only
    # sees status=400. INFO, not WARNING: a short essay is normal user behaviour.
    try:
        validate_input(question, essay)
    except HTTPException as exc:
        logger.info("validation failed code=%s", exc.detail["code"])
        raise


# ------------------------------------------------------------------
# Score (runs in a worker thread, inside the score gate)
# ------------------------------------------------------------------

def score_essay(
    question: str,
    essay: str,
    engine: BandItInferenceEngine,
    wait_ms: int = 0,
) -> ScoreResponse:
    """
    Runs inference on ALREADY-VALIDATED input and returns a structured response.

    Call check_input() first. routers/scoring.py runs this through the score
    gate (ratelimit/score_gate.py), which passes wait_ms (time spent waiting
    for a permit) as the last argument. It knows nothing about HTTP routing —
    it takes plain strings, returns a Pydantic model.

    Args:
        question: IELTS task question string
        essay:    candidate essay string
        engine:   loaded BandItInferenceEngine from app.state
        wait_ms:  time this request waited in the score gate's line

    Returns:
        ScoreResponse with scores + meta

    Raises:
        HTTPException 500 on inference failure
    """

    # Call the model — wrap in try/except so inference crashes
    # return a clean 500 instead of an ugly unhandled exception
    t0 = time.perf_counter()
    try:
        result = engine.score_with_metadata(question, essay)
    except Exception as e:
        # Type + traceback in OUR log (message redacted); never str(e) to the client.
        logger.exception("inference failed error=%s", type(e).__name__)
        raise HTTPException(
            status_code=500,
            detail={
                "code":    "INFERENCE_ERROR",
                "message": "Model inference failed."
            }
        )

    # Map engine output → response schema
    # engine returns keys like "Task_Response" (training column names)
    # API contract uses snake_case: "task_response"
    raw_scores = result["scores"]

    # Counts and derived numbers only — never the essay or question text.
    # Question and essay are tokenized SEPARATELY (dual encoder), each up to
    # MAX_LENGTH, so essay_tokens alone decides truncation.
    # wait_ms vs inference_ms: slow because of the line, or because of the model?
    logger.info(
        "score done essay_words=%d question_words=%d essay_tokens=%d truncated=%s "
        "tokens_dropped=%d tr=%.1f cc=%.1f lr=%.1f gra=%.1f overall=%.1f "
        "wait_ms=%d inference_ms=%d",
        result["word_count"], len(question.split()),
        result["token_count"], result["truncated"],
        max(0, result["token_count"] - MAX_LENGTH),
        raw_scores["Task_Response"], raw_scores["Coherence_Cohesion"],
        raw_scores["Lexical_Resource"], raw_scores["Range_Accuracy"],
        raw_scores["Overall"],
        wait_ms,
        (time.perf_counter() - t0) * 1000,
    )

    return ScoreResponse(
        scores=Scores(
            task_response              = raw_scores["Task_Response"],
            coherence_cohesion         = raw_scores["Coherence_Cohesion"],
            lexical_resource           = raw_scores["Lexical_Resource"],
            grammatical_range_accuracy = raw_scores["Range_Accuracy"],
            overall                    = raw_scores["Overall"],
        ),
        meta=Meta(
            word_count = result["word_count"],
            truncated  = result["truncated"],
        )
    )