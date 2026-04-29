from fastapi import APIRouter, HTTPException
from core.schemas import CompletionRequest, RouterResponse
from router.engine import route_request

router = APIRouter()


@router.post("/completions", response_model=RouterResponse)
def completions(request: CompletionRequest) -> RouterResponse:
    """
    Send a prompt to the autopilot. The router decides which model to use.
    Returns the response along with routing metadata and cost breakdown.
    """
    try:
        return route_request(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
