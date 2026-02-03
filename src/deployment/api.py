"""
API Module

FastAPI-based REST API for options ML model serving.
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .inference import InferencePipeline, PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)


# Pydantic Models for API
class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: str
    version: str
    models_loaded: List[str]


class PredictionRequestModel(BaseModel):
    """API prediction request model."""
    symbol: str = Field(..., description="Ticker symbol")
    features: Optional[Dict[str, Any]] = Field(
        None,
        description="Pre-computed features"
    )
    raw_data: Optional[Dict[str, Any]] = Field(
        None,
        description="Raw market data for feature computation"
    )


class PredictionResponseModel(BaseModel):
    """API prediction response model."""
    request_id: str
    symbol: str
    timestamp: str
    predictions: Dict[str, Any]
    confidence: float
    strategy_recommendation: Optional[str]
    strategy_scores: Dict[str, float]
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    requests: List[PredictionRequestModel]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponseModel]
    total_latency_ms: float


class StrategyRecommendation(BaseModel):
    """Detailed strategy recommendation."""
    symbol: str
    strategy: str
    confidence: float
    entry_conditions: Dict[str, Any]
    risk_parameters: Dict[str, Any]
    expected_payoff: Dict[str, float]


class OptionsAPI:
    """
    FastAPI-based API for options ML predictions.
    """
    
    def __init__(
        self,
        model_dir: str = "./models",
        config: Optional[Dict[str, Any]] = None
    ):
        self.config = config or {}
        self.pipeline = InferencePipeline(model_dir, config)
        self.app = self._create_app()
        
    def _create_app(self) -> FastAPI:
        """Create and configure FastAPI application."""
        app = FastAPI(
            title="Options ML API",
            description="ML-based options strategy prediction API",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # CORS middleware
        app.add_middleware(
            CORSMiddleware,
            allow_origins=self.config.get('cors_origins', ["*"]),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        # Register routes
        self._register_routes(app)
        
        # Startup/shutdown events
        @app.on_event("startup")
        async def startup():
            logger.info("Starting Options ML API")
            self.pipeline.initialize()
        
        @app.on_event("shutdown")
        async def shutdown():
            logger.info("Shutting down Options ML API")
            self.pipeline.shutdown()
        
        return app
    
    def _register_routes(self, app: FastAPI) -> None:
        """Register API routes."""
        
        @app.get("/health", response_model=HealthResponse)
        async def health_check():
            """Check API health and loaded models."""
            return HealthResponse(
                status="healthy",
                timestamp=datetime.now().isoformat(),
                version="1.0.0",
                models_loaded=list(self.pipeline._models.keys())
            )
        
        @app.post("/predict", response_model=PredictionResponseModel)
        async def predict(request: PredictionRequestModel):
            """Generate prediction for a single symbol."""
            try:
                pred_request = PredictionRequest(
                    symbol=request.symbol,
                    timestamp=datetime.now(),
                    features=request.features,
                    raw_data=request.raw_data
                )
                
                response = self.pipeline.predict(pred_request)
                
                return PredictionResponseModel(
                    request_id=response.request_id,
                    symbol=response.symbol,
                    timestamp=response.timestamp.isoformat(),
                    predictions=response.predictions,
                    confidence=response.confidence,
                    strategy_recommendation=response.strategy_recommendation,
                    strategy_scores=response.metadata.get('strategy_scores', {}),
                    latency_ms=response.latency_ms
                )
                
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                logger.error(f"Prediction error: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @app.post("/predict/batch", response_model=BatchPredictionResponse)
        async def batch_predict(request: BatchPredictionRequest):
            """Generate predictions for multiple symbols."""
            start_time = datetime.now()
            
            try:
                pred_requests = [
                    PredictionRequest(
                        symbol=r.symbol,
                        timestamp=datetime.now(),
                        features=r.features,
                        raw_data=r.raw_data
                    )
                    for r in request.requests
                ]
                
                responses = self.pipeline.batch_predict(pred_requests)
                
                predictions = [
                    PredictionResponseModel(
                        request_id=r.request_id,
                        symbol=r.symbol,
                        timestamp=r.timestamp.isoformat(),
                        predictions=r.predictions,
                        confidence=r.confidence,
                        strategy_recommendation=r.strategy_recommendation,
                        strategy_scores=r.metadata.get('strategy_scores', {}),
                        latency_ms=r.latency_ms
                    )
                    for r in responses
                ]
                
                total_latency = (datetime.now() - start_time).total_seconds() * 1000
                
                return BatchPredictionResponse(
                    predictions=predictions,
                    total_latency_ms=total_latency
                )
                
            except Exception as e:
                logger.error(f"Batch prediction error: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @app.get("/strategies/{symbol}", response_model=StrategyRecommendation)
        async def get_strategy_recommendation(
            symbol: str,
            include_risk: bool = True
        ):
            """Get detailed strategy recommendation for a symbol."""
            try:
                # This would typically fetch real-time data
                # For now, return a placeholder
                return StrategyRecommendation(
                    symbol=symbol,
                    strategy="iron_condor",
                    confidence=0.75,
                    entry_conditions={
                        "iv_percentile": 80,
                        "days_to_expiration": 30,
                        "delta": 0.16
                    },
                    risk_parameters={
                        "max_loss": 500,
                        "max_profit": 200,
                        "probability_of_profit": 0.68
                    },
                    expected_payoff={
                        "best_case": 200,
                        "worst_case": -500,
                        "expected_value": 50
                    }
                )
                
            except Exception as e:
                logger.error(f"Strategy recommendation error: {e}")
                raise HTTPException(status_code=500, detail="Internal server error")
        
        @app.get("/models")
        async def list_models():
            """List available models and their status."""
            return {
                "models": self.pipeline.model_loader.get_loaded_models(),
                "available": list(self.pipeline._models.keys())
            }
        
        @app.post("/models/{model_name}/reload")
        async def reload_model(
            model_name: str,
            background_tasks: BackgroundTasks
        ):
            """Reload a specific model."""
            try:
                self.pipeline.model_loader.unload_model(model_name)
                self.pipeline._models[model_name] = \
                    self.pipeline.model_loader.load_model(model_name)
                return {"status": "success", "model": model_name}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))


def create_app(
    model_dir: str = "./models",
    config: Optional[Dict[str, Any]] = None
) -> FastAPI:
    """Factory function to create the API application."""
    api = OptionsAPI(model_dir, config)
    return api.app


# For running with uvicorn directly
if __name__ == "__main__":
    import uvicorn
    
    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
