"""
BandIt feedback router
POST /feedback — generates criterion-aligned IELTS examiner feedback
"""

import logging

from anthropic import APIConnectionError, APIStatusError, RateLimitError
from fastapi import APIRouter, Depends, HTTPException, Request

from ratelimit.dependency import limit_feedback
from schemas.requests import FeedbackRequest
from schemas.responses import FeedbackResponse
from services.feedback import generate_feedback


logger = logging.getLogger(__name__)

router = APIRouter()

LLM_UNAVAILABLE_RETRY_AFTER_S = 30


def _claude_unavailable(e: Exception) -> bool:
    """Claude is slow, down or overloaded — not our bug → 503, WARNING.

    Raised after the SDK's own retry (LLM_MAX_RETRIES). Matches PUBLIC
    classes + status code only: in anthropic 0.104.0, OverloadedError (529)
    exists but is not exported, and other 5xx arrive as InternalServerError —
    both are APIStatusError with status_code >= 500.
    """
    if isinstance(e, (APIConnectionError, RateLimitError)):   # incl. APITimeoutError
        return True
    return isinstance(e, APIStatusError) and e.status_code >= 500


@router.post("/feedback", response_model=FeedbackResponse, dependencies=[Depends(limit_feedback)])
def feedback(request: Request, body: FeedbackRequest):
    # The rate-limit dependency (async, event loop) runs first: a refused
    # request gets its 429/503 there and never reaches this thread.
    # Plain `def`, not `async def`: generate_feedback makes BLOCKING calls
    # (embedding, Chroma query, a multi-second Claude call). FastAPI runs a
    # `def` endpoint on a worker thread, so the event loop stays free for
    # other requests. Inside `async def` these calls would freeze the loop
    # and serialize every request. (Planned: full async stack — see to-do.)
    try:
        feedback_text = generate_feedback(
            question  = body.question,
            essay     = body.essay,
            scores    = body.scores,
            tone      = body.tone,
            app_state = request.app.state,
        )
    except Exception as e:
        if _claude_unavailable(e):
            logger.warning(
                "llm failed error=%s status_code=%s",
                type(e).__name__, getattr(e, "status_code", "-"),
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "LLM_UNAVAILABLE",
                    "message": "Feedback is temporarily unavailable, please try again later.",
                },
                headers={"Retry-After": str(LLM_UNAVAILABLE_RETRY_AFTER_S)},
            )
        # Every other failure here is server-side (embedding, Chroma, Claude): input
        # was already validated by pydantic (422) before this route ran.
        # Log type + traceback (message redacted by the formatter) and a safe
        # status_code when the error has one (Anthropic API errors do).
        logger.exception(
            "feedback failed error=%s status_code=%s",
            type(e).__name__, getattr(e, "status_code", "-"),
        )
        # The client gets a stable code + x-request-id, never internals.
        raise HTTPException(status_code=500, detail="FEEDBACK_ERROR")

    return FeedbackResponse(feedback=feedback_text)