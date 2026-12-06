import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from ratelimit.dependency import limit_score
from ratelimit.score_gate import ScoreBusy
from schemas.requests import ScoreRequest
from schemas.responses import ScoreResponse
from services.scoring import check_input, score_essay


logger = logging.getLogger(__name__)

router = APIRouter()

SCORE_BUSY_RETRY_AFTER_S = 10


@router.post("/score", response_model=ScoreResponse, dependencies=[Depends(limit_score)])
async def score(request: Request, body: ScoreRequest) -> ScoreResponse:
    """
    POST /score

    Scores an IELTS Task 2 essay across 4 criteria.
    Overall is computed server-side as the mean of the 4 sub-scores,
    rounded to the nearest 0.5.

    Flow:
        ① limit_score (dependency)  per-client rate limit (Redis) → 429
        ② check_input               cheap validation, on the loop  → 400
        ③ score gate                is the CPU free right now?     → 503 SCORE_BUSY
                                    then the forward pass in a worker thread
        ④ response

    `async def` on purpose (decision 11a): waiting for a permit happens on
    the event loop, holding no thread. The BLOCKING forward pass still runs
    in a worker thread — the gate sends it there via to_thread.run_sync.
    Never call blocking code directly in this function.

    All validation and business logic lives in services/scoring.py.
    """
    check_input(body.question, body.essay)

    state = request.app.state
    try:
        return await state.score_gate.run(
            score_essay, body.question, body.essay, state.inference_engine,
        )
    except ScoreBusy as busy:
        # Expected under load, like a 429 — INFO, counted in launch stats.
        logger.info(
            "score busy reason=%s waiting=%d wait_ms=%d",
            busy.reason, busy.waiting, busy.wait_ms,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "SCORE_BUSY",
                "message": "Scoring is busy right now, please try again in a moment.",
            },
            headers={"Retry-After": str(SCORE_BUSY_RETRY_AFTER_S)},
        )