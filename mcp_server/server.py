
from mcp.server.mcpserver import MCPServer

from app.services.incident_service import (
    IncidentService,
    AnalysisFailure,
    InvalidInputError,
)
from app.utils.logger import get_logger

logger = get_logger(__name__)

MAX_SEARCH_QUERY_CHARS = 12_000


def create_mcp_server(service: IncidentService) -> MCPServer:
    """Create MCP tools using the existing incident intelligence service."""

    mcp = MCPServer("DevOps Incident Intelligence")

    # TOOL 1: System Health
    @mcp.tool()
    def check_system_health() -> dict:
        """Check the incident service and ChromaDB knowledge base."""

        database_available = service.retriever.ping()

        try:
            incident_count = (
                service.retriever.count()
                if database_available
                else None
            )
        except Exception:
            logger.exception("MCP health check could not count indexed incidents")
            database_available = False
            incident_count = None

        return {
            "status": "healthy" if database_available else "degraded",
            "vector_database": (
                "connected" if database_available else "unavailable"
            ),
            "indexed_incidents": incident_count,
        }

    # TOOL 2: Analyze Incident
    @mcp.tool()
    def analyze_incident(incident_text: str) -> dict:
        """
        Analyze a DevOps incident using AI and historical evidence.
        Returns severity, root cause, recommendations,
        extracted signals, and similar incidents.
        """

        try:
            outcome = service.analyze_text(incident_text)

            return {
                "status": "success",
                "analysis": outcome.analysis.model_dump(mode="json"),
                "similar_incidents": [
                    incident.model_dump(mode="json")
                    for incident in outcome.similar
                ],
                "extracted_signals": outcome.signals.model_dump(
                    mode="json",
                    exclude={"cleaned_text", "retrieval_query"},
                ),
            }

        except AnalysisFailure as exc:
            return {
                "status": "analysis_failed",
                "error": exc.message,
                "error_code": exc.code,
                "similar_incidents": [
                    incident.model_dump(mode="json")
                    for incident in exc.similar
                ],
            }

        except InvalidInputError as exc:
            return {
                "status": "invalid_input",
                "error": str(exc),
            }
        except Exception:
            logger.exception("MCP incident analysis failed unexpectedly")
            return {
                "status": "analysis_failed",
                "error": "Incident analysis failed unexpectedly.",
                "error_code": "analysis_error",
                "similar_incidents": [],
            }

    # TOOL 3: Search Similar Incidents
    @mcp.tool()
    def search_similar_incidents(
        query: str,
        limit: int = 5,
    ) -> dict:
        """
        Search historical incidents using semantic similarity.
        Uses ChromaDB directly without invoking the LLM.
        Returns matching incidents ranked by similarity.
        """

        try:
            if not query or not query.strip():
                return {
                    "status": "invalid_input",
                    "error": "Search query cannot be empty.",
                }

            if len(query) > MAX_SEARCH_QUERY_CHARS:
                return {
                    "status": "invalid_input",
                    "error": (
                        "Search query cannot exceed "
                        f"{MAX_SEARCH_QUERY_CHARS:,} characters."
                    ),
                }

            if not 1 <= limit <= 10:
                return {
                    "status": "invalid_input",
                    "error": "Limit must be between 1 and 10.",
                }

            incidents = service.retriever.retrieve_similar_incidents(
                query=query,
                top_k=limit,
            )

            return {
                "status": "success",
                "query": query.strip(),
                "results_count": len(incidents),
                "similar_incidents": [
                    incident.model_dump(mode="json")
                    for incident in incidents
                ],
            }

        except Exception as exc:
            logger.exception("MCP similar-incident search failed")
            return {
                "status": "search_failed",
                "error": (
                    f"Historical incident search failed: "
                    f"{type(exc).__name__}"
                ),
            }

    # TOOL 4: Get Incident Details
    @mcp.tool()
    def get_incident_details(incident_id: str) -> dict:
        """
        Retrieve complete details of a historical incident
        using its unique incident ID.
        Does not invoke the LLM or modify the database.
        """

        try:
            if not incident_id or not incident_id.strip():
                return {
                    "status": "invalid_input",
                    "error": "Incident ID cannot be empty.",
                }

            incident = service.get_incident(incident_id.strip())

            if incident is None:
                return {
                    "status": "not_found",
                    "incident_id": incident_id.strip(),
                    "error": "No incident found with the supplied ID.",
                }

            return {
                "status": "success",
                "incident": incident.model_dump(mode="json"),
            }

        except Exception as exc:
            logger.exception("MCP incident detail retrieval failed")
            return {
                "status": "retrieval_failed",
                "error": (
                    f"Incident retrieval failed: {type(exc).__name__}"
                ),
            }

    return mcp
