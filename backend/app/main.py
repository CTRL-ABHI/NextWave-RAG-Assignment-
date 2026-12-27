import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import AppServices, build_services
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging_config import setup_logging

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    services: AppServices | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is not None:
            app.state.services = services
        else:
            logger.info("Initializing FinBase RAG services...")
            app.state.services = build_services(cfg)
            logger.info(
                "Ready: %d chunks indexed, llm_configured=%s",
                app.state.services.vector_store.count(),
                cfg.is_llm_configured,
            )
        yield

    application = FastAPI(
        title="FinBase Customer Support Assistant",
        description="Grounded RAG API over FinBase financial product policies and SOPs.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    application.include_router(router)
    return application


app = create_app()
