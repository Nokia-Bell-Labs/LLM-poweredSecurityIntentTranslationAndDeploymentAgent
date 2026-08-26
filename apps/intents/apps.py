import logging
import os

from django.apps import AppConfig

logger = logging.getLogger(__name__)


class IntentsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "apps.intents"
    label = "intents"

    def ready(self) -> None:
        from django.conf import settings
        from tools.fs_tools import validate_path_configuration
        from tools.tool_docs import validate_tool_manifest

        validate_path_configuration()
        validate_tool_manifest()
        if os.geteuid() == 0 and not getattr(
            settings, "ALLOW_PRIVILEGED_PROCESS", False
        ):
            raise RuntimeError(
                "Refusing to run the web application as root; use a dedicated "
                "service account or explicitly set ALLOW_PRIVILEGED_PROCESS=true"
            )

        # App lifecycle may import datastores here for one-time connectivity.
        # Feature code must use LoggerRetrieverModule only.
        if getattr(settings, "SKIP_DATASTORE_INIT", False):
            logger.info("SKIP_DATASTORE_INIT: skipping datastore startup.")
            return

        from datastores.mongo_store import connect_mongodb

        connect_mongodb()

        from datastores.neo4j_store import get_neo4j_store

        get_neo4j_store()

        from datastores.vector_store import get_chroma_client

        try:
            get_chroma_client().heartbeat()
            logger.info("ChromaDB reachable.")
        except Exception as e:
            logger.warning(
                "ChromaDB not reachable at startup. Will retry on first use: %s",
                e,
            )

        from modules.logger_retriever import get_logger_retriever
        from modules.task_deployment import quarantine_invalid_persisted_intents
        from tools.registry import get_registry

        logger_retriever = get_logger_retriever()
        quarantine_invalid_persisted_intents(logger_retriever, get_registry())

        if getattr(settings, "SEED_VECTOR_STORE_ON_STARTUP", False):
            try:
                from apps.intents.management.commands.seed_vector_store import (
                    seed_vector_store,
                )

                seed_vector_store()
            except Exception as e:
                logger.warning("Vector store seed skipped: %s", e)
