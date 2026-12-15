"""
FastAPI Backend Application for HarpyAI.

Provides REST APIs and WebSocket live streaming over the existing
HarpyPredictor, PacketSniffer, FlowBuilder, and JSONL alert pipeline.
Binds to localhost (127.0.0.1) by default.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import (
    CaptureStartRequest,
    CaptureStatusResponse,
    CSVPredictionSummary,
    HealthResponse,
    InterfaceInfo,
    ModelInfoResponse,
    ModelSelectRequest,
    PredictionResponse,
    SingleFlowRequest,
)
from backend.service import (
    CaptureAlreadyRunningError,
    IDSService,
    UnauthorizedInterfaceError,
)

logger = logging.getLogger("harpyai.backend.app")

MAX_CSV_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit


def create_app(ids_service: IDSService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    service = ids_service or IDSService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        service.stop_capture()

    app = FastAPI(
        title="HarpyAI Intrusion Detection API",
        version="0.1.0",
        description="Modular REST + WebSocket API for HarpyAI IDS (Experimental).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.ids_service = service

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        status = service.get_status()
        return HealthResponse(
            status="ok",
            model_loaded=service.predictor is not None,
            model_name=status["model_name"],
            capturing=status["running"],
        )

    @app.get("/api/interfaces", response_model=list[InterfaceInfo])
    def interfaces() -> list[InterfaceInfo]:
        return [InterfaceInfo(**item) for item in service.get_authorized_interfaces()]

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        return ModelInfoResponse(**service.get_model_info())

    @app.post("/api/model/select", response_model=ModelInfoResponse)
    def select_model(req: ModelSelectRequest) -> ModelInfoResponse:
        try:
            return ModelInfoResponse(**service.switch_model(req.model))
        except CaptureAlreadyRunningError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/capture/start", response_model=CaptureStatusResponse)
    def start_capture(req: CaptureStartRequest) -> CaptureStatusResponse:
        try:
            st = service.start_capture(
                interface=req.interface,
                duration_s=req.duration_s,
                batch_size=req.batch_size,
                max_queue_size=req.max_queue_size,
                log_benign=req.log_benign,
            )
            return CaptureStatusResponse(**st)
        except UnauthorizedInterfaceError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except CaptureAlreadyRunningError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/capture/stop", response_model=CaptureStatusResponse)
    def stop_capture() -> CaptureStatusResponse:
        return CaptureStatusResponse(**service.stop_capture())

    @app.get("/api/capture/status", response_model=CaptureStatusResponse)
    def capture_status() -> CaptureStatusResponse:
        return CaptureStatusResponse(**service.get_status())

    @app.get("/api/stats")
    def stats() -> dict:
        return service.get_stats()

    @app.get("/api/alerts")
    def alerts(
        limit: int = Query(default=100, ge=1, le=500),
        attacks_only: bool = Query(default=True),
        label: str | None = Query(default=None),
    ) -> list[dict]:
        return service.get_alerts(limit=limit, attacks_only=attacks_only, label=label)

    @app.get("/api/sessions")
    def sessions(limit: int = Query(default=50, ge=1, le=200)) -> list[dict]:
        return service.get_sessions(limit=limit)

    @app.post("/api/predict/flow", response_model=PredictionResponse)
    def predict_flow(req: SingleFlowRequest) -> PredictionResponse:
        try:
            result = service.predictor.predict_one(req.flow)
            return PredictionResponse(**result)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/predict/csv", response_model=CSVPredictionSummary)
    async def predict_csv(
        file: UploadFile = File(...),
        sample_limit: int = Query(default=50, ge=1, le=500),
    ) -> CSVPredictionSummary:
        filename = (file.filename or "").lower()
        if not filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only .csv files are supported.")

        raw_bytes = await file.read()
        if len(raw_bytes) > MAX_CSV_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"CSV exceeds max upload limit of {MAX_CSV_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            preds_df, val_stats, elapsed_ms = service.predictor.predict_csv(
                tmp_path, return_probs=False
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        counts = (
            preds_df["predicted_label"].value_counts().to_dict()
            if not preds_df.empty
            else {}
        )
        samples = (
            preds_df.head(sample_limit).to_dict(orient="records")
            if not preds_df.empty
            else []
        )
        return CSVPredictionSummary(
            model_name=service.predictor.config.model_name,
            validation_stats=val_stats.to_dict(),
            elapsed_ms=elapsed_ms,
            label_counts={str(k): int(v) for k, v in counts.items()},
            sample_predictions=samples,
        )

    @app.websocket("/ws/live")
    async def websocket_live(websocket: WebSocket) -> None:
        await websocket.accept()
        last_seen_count = 0
        try:
            while True:
                all_alerts = service.get_alerts(limit=500, attacks_only=False)
                new_alerts = all_alerts[last_seen_count:] if len(all_alerts) >= last_seen_count else all_alerts
                last_seen_count = len(all_alerts)
                await websocket.send_json(
                    {
                        "status": service.get_status(),
                        "stats": service.get_stats(),
                        "new_alerts": new_alerts,
                    }
                )
                await asyncio.sleep(1.0)
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected from /ws/live")

    return app


app = create_app()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)
