from fastapi import APIRouter
from logging_db.writer import get_cost_summary

router = APIRouter()


@router.get("/stats")
def stats():
    """Returns cost savings summary and routing statistics."""
    return get_cost_summary()
