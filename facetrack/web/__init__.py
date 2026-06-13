"""FaceTrack web layer: FastAPI app serving /api/v1 + the dashboard.

THE ONE-KITCHEN RULE (see CLAUDE.md): every mutation reachable from pages
MUST exist on /api/v1. Pages and API handlers are thin wrappers over the
same functions in ``web.services`` - zero business logic in routes.
"""
