from __future__ import annotations

import logging
from datetime import datetime, timezone
from uuid import uuid4

import mongoengine as me
from django.conf import settings

logger = logging.getLogger(__name__)


def connect_mongodb() -> None:
    """
    Called once from AppConfig.ready().
    Uses mongoengine.connect() with the full MONGODB_URI.
    """
    try:
        me.connect(host=settings.MONGODB_URI, alias="default")
        logger.info("MongoDB connection established.")
    except Exception as e:
        logger.error("MongoDB connection failed: %s", e)
        raise


class ReasoningLog(me.Document):
    reasoning_id = me.StringField(primary_key=True, default=lambda: str(uuid4()))
    module = me.StringField(required=True)
    operation = me.StringField(required=True)
    intent_id = me.StringField(required=True)
    summary = me.StringField(required=True)
    created_at = me.DateTimeField(default=lambda: datetime.now(timezone.utc))

    meta = {
        "collection": "reasoning_logs",
        "indexes": [
            "intent_id",
            {"fields": ["created_at"], "expireAfterSeconds": 7776000},
        ],
    }


class InteractionLog(me.Document):
    interaction_id = me.StringField(primary_key=True, default=lambda: str(uuid4()))
    intent_id = me.StringField(required=True)
    interaction_type = me.StringField(required=True)
    message = me.StringField(required=True)
    user_response = me.StringField()
    created_at = me.DateTimeField(default=lambda: datetime.now(timezone.utc))

    meta = {
        "collection": "interaction_logs",
        "indexes": ["intent_id", "created_at"],
    }


class ExecutionLog(me.Document):
    log_id = me.StringField(primary_key=True, default=lambda: str(uuid4()))
    intent_id = me.StringField(required=True)
    task_id = me.StringField(required=True)
    tool_id = me.StringField(required=True)
    arguments = me.DictField()
    success = me.BooleanField(required=True)
    stdout = me.StringField(default="")
    stderr = me.StringField(default="")
    error = me.StringField()
    snapshot = me.DictField()
    created_at = me.DateTimeField(default=lambda: datetime.now(timezone.utc))

    meta = {
        "collection": "execution_logs",
        "indexes": ["intent_id", "task_id", "created_at"],
    }


def save_reasoning(module: str, operation: str, intent_id: str, summary: str) -> str:
    log = ReasoningLog(
        module=module,
        operation=operation,
        intent_id=intent_id,
        summary=summary,
    )
    log.save()
    return log.reasoning_id


def get_reasoning_for_intent(intent_id: str) -> list[dict]:
    logs = ReasoningLog.objects(intent_id=intent_id).order_by("created_at")
    return [log.to_mongo().to_dict() for log in logs]


def save_interaction(intent_id: str, interaction_type: str, message: str) -> str:
    log = InteractionLog(
        intent_id=intent_id,
        interaction_type=interaction_type,
        message=message,
    )
    log.save()
    return log.interaction_id


def update_interaction_response(interaction_id: str, user_response: str) -> None:
    InteractionLog.objects(interaction_id=interaction_id).update_one(
        set__user_response=user_response
    )


def get_interactions_for_intent(intent_id: str) -> list[dict]:
    logs = InteractionLog.objects(intent_id=intent_id).order_by("created_at")
    return [log.to_mongo().to_dict() for log in logs]


def save_execution_log(
    intent_id: str,
    task_id: str,
    tool_id: str,
    arguments: dict,
    success: bool,
    stdout: str,
    stderr: str,
    error: str | None,
    snapshot: dict,
) -> str:
    log = ExecutionLog(
        intent_id=intent_id,
        task_id=task_id,
        tool_id=tool_id,
        arguments=arguments,
        success=success,
        stdout=stdout,
        stderr=stderr,
        error=error,
        snapshot=snapshot,
    )
    log.save()
    return log.log_id


def get_execution_logs_for_intent(intent_id: str) -> list[dict]:
    logs = ExecutionLog.objects(intent_id=intent_id).order_by("created_at")
    return [log.to_mongo().to_dict() for log in logs]
