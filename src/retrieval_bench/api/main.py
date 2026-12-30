"""HTTP API for searching a corpus and comparing retrieval systems side by side."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse

from retrieval_bench.api.schemas import (
    BenchmarkSummaryResponse,
    CompareRequest,
    CompareResponse,
    ErrorResponse,
    HealthResponse,
    SearchRequest,
    SearchResponse,
    SystemsResponse,
)
from retrieval_bench.api.service import (
    SearchService,
    Settings,
    UnknownDatasetError,
    UnknownSystemError,
    load_service,
)


def get_service(request: Request) -> SearchService:
    return request.app.state.service


Service = Annotated[SearchService, Depends(get_service)]
_NOT_FOUND = {404: {"model": ErrorResponse}}


async def _not_found(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(error)})


def create_app(
    load: Callable[[], SearchService] = lambda: load_service(Settings.from_env()),
) -> FastAPI:
    """Build the application. ``load`` runs once, when the server starts."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = load()
        yield

    app = FastAPI(
        title="hybrid-retrieval-bench",
        summary="Search a corpus with BM25, dense and hybrid retrieval, and compare the rankings.",
        version=version("hybrid-retrieval-bench"),
        lifespan=lifespan,
    )
    app.add_exception_handler(UnknownSystemError, _not_found)
    app.add_exception_handler(UnknownDatasetError, _not_found)

    # The endpoints are synchronous, so FastAPI runs them in worker threads and a slow query does
    # not block the event loop.
    @app.get("/health", tags=["service"])
    def health(service: Service) -> HealthResponse:
        """What is being served, and whether it is real benchmark data or the demo corpus."""
        return service.health()

    @app.get("/systems", tags=["service"])
    def systems(service: Service) -> SystemsResponse:
        """The loaded systems, and why any requested system was skipped."""
        return service.describe_systems()

    @app.post("/search", tags=["retrieval"], responses=_NOT_FOUND)
    def search(body: SearchRequest, service: Service) -> SearchResponse:
        """Rank documents with one system. BM25 may return fewer than ``top_k`` documents."""
        return service.search(body.query, body.system, body.top_k)

    @app.post("/compare", tags=["retrieval"], responses=_NOT_FOUND)
    def compare(body: CompareRequest, service: Service) -> CompareResponse:
        """Run 2 to 4 systems on one query and compare each with the first."""
        return service.compare(body.query, body.systems, body.top_k)

    @app.get("/benchmark/summary", tags=["benchmark"], responses=_NOT_FOUND)
    def benchmark_summary(
        service: Service,
        dataset: Annotated[str | None, Query(description="scifact or fiqa")] = None,
    ) -> BenchmarkSummaryResponse:
        """The offline benchmark results and significance tests tracked in the repository.

        With ``dataset``, entries of the other dataset and ranges over both are left out.
        """
        return service.offline.summary(dataset)

    return app


app = create_app()
