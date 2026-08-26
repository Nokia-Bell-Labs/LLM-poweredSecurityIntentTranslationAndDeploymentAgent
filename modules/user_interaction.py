"""Structured audit logging for every user–system interaction."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from modules.logger_retriever import LoggerRetrieverModule

if TYPE_CHECKING:
    from models.irm import IRM

logger = logging.getLogger(__name__)

CLARIFICATION_REQUEST = "clarification_request"
CLARIFICATION_RESPONSE = "clarification_response"
IRM_APPROVAL_REQUEST = "irm_approval_request"
IRM_APPROVAL_RESPONSE = "irm_approval_response"
IRM_REVISION_REQUEST = "irm_revision_request"
EXECUTION_QUEUE_APPROVAL = "execution_queue_approval"
EXECUTION_QUEUE_RESPONSE = "execution_queue_response"
EXECUTION_COMPLETE = "execution_complete"
EXECUTION_FAILED = "execution_failed"
DELETION_APPROVAL = "deletion_approval"
DELETION_RESPONSE = "deletion_response"
DELETION_COMPLETE = "deletion_complete"
DELETION_FAILED = "deletion_failed"
ROLLBACK_APPROVAL = "rollback_approval"
ROLLBACK_RESPONSE = "rollback_response"
DELETION_INITIATED = "deletion_initiated"
NOTIFICATION = "notification"
WORKFLOW_TERMINATION = "workflow_termination"


def _build_failure_message(
    failed_task_id: str,
    rollback_succeeded: bool,
    requires_manual_intervention: list[str],
) -> str:
    base = f"Task '{failed_task_id}' failed."
    if rollback_succeeded:
        return base + " All previously executed tasks have been rolled back successfully."
    elif requires_manual_intervention:
        task_list = ", ".join(requires_manual_intervention)
        return (
            base + " Rollback partially failed. The following tasks require manual "
            f"intervention to restore system state: {task_list}"
        )
    else:
        return base + " Rollback was not attempted."


def _enrich_queue_items(queue: list[dict]) -> list[dict]:
    enriched_queue: list[dict] = []
    for i, task in enumerate(queue):
        enriched_queue.append(
            {
                **task,
                "step": i + 1,
                "display": (
                    f"Step {i + 1}: {task['tool_id']} with arguments {task['arguments']}"
                ),
            }
        )
    return enriched_queue


class UserInteractionModule:
    def __init__(self, logger_retriever: LoggerRetrieverModule) -> None:
        self.logger = logger_retriever

    def request_clarification(
        self,
        intent_id: str,
        question: str,
        round_number: int,
        clarification_limit: int,
    ) -> str:
        message = {
            "question": question,
            "round_number": round_number,
            "clarification_limit": clarification_limit,
            "hint": (
                f"Round {round_number} of {clarification_limit}. "
                "Please answer the question to continue."
            ),
        }
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": CLARIFICATION_REQUEST,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged clarification_request for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def record_clarification_response(
        self, interaction_id: str, user_response: str
    ) -> None:
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "update_response",
            {"interaction_id": interaction_id, "user_response": user_response},
        )
        logger.debug("Recorded clarification_response for interaction %s", interaction_id)

    def present_irm_for_approval(
        self, intent_id: str, irm: "IRM", revision_count: int = 0
    ) -> str:
        message = {
            "irm": irm.to_full_dict(),
            "revision_count": revision_count,
            "revision_limit": 3,
            "instructions": (
                "Review the Intent Representation Model below. "
                "Approve if it correctly captures your intent, or provide feedback to revise it. "
                f"You have {3 - revision_count} revision(s) remaining."
            ),
        }
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": IRM_APPROVAL_REQUEST,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged irm_approval_request for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def record_irm_approval(self, interaction_id: str, approved: bool) -> None:
        response_json = json.dumps({"approved": approved})
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "update_response",
            {"interaction_id": interaction_id, "user_response": response_json},
        )
        logger.debug("Recorded irm_approval_response for interaction %s", interaction_id)

    def record_irm_revision_request(
        self,
        intent_id: str,
        interaction_id: str,
        feedback: str,
        revision_count: int,
    ) -> None:
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "update_response",
            {
                "interaction_id": interaction_id,
                "user_response": json.dumps({"approved": False, "feedback": feedback}),
            },
        )
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": IRM_REVISION_REQUEST,
                "message": json.dumps(
                    {
                        "feedback": feedback,
                        "revision_count": revision_count,
                        "revision_limit": 3,
                    }
                ),
            },
        )
        logger.debug(
            "Recorded irm_revision for intent %s (prior interaction %s)",
            intent_id,
            interaction_id,
        )

    def present_execution_queue(self, intent_id: str, queue: list[dict]) -> str:
        enriched_queue = _enrich_queue_items(queue)
        irreversible_tasks = [t for t in enriched_queue if not t.get("rollback_tool_id")]
        message: dict = {
            "queue": enriched_queue,
            "task_count": len(queue),
            "irreversible_tasks": irreversible_tasks,
            "instructions": (
                "Review the execution plan below. Tasks will run in the order shown. "
                "Approve to begin execution or cancel to abort."
            ),
        }
        if irreversible_tasks:
            message["irreversible_warning"] = (
                f"{len(irreversible_tasks)} task(s) cannot be undone: "
                + ", ".join(t["tool_id"] for t in irreversible_tasks)
            )
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": EXECUTION_QUEUE_APPROVAL,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged execution_queue_approval for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def record_execution_queue_response(
        self, interaction_id: str, approved: bool
    ) -> None:
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "update_response",
            {
                "interaction_id": interaction_id,
                "user_response": json.dumps({"approved": approved}),
            },
        )
        logger.debug(
            "Recorded execution_queue_response for interaction %s", interaction_id
        )

    def notify_execution_complete(
        self, intent_id: str, completed_task_ids: list[str]
    ) -> str:
        message = {
            "result": "success",
            "intent_status": "active",
            "completed_tasks": completed_task_ids,
            "task_count": len(completed_task_ids),
            "message": (
                "Intent deployed successfully. "
                f"{len(completed_task_ids)} task(s) executed."
            ),
        }
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": EXECUTION_COMPLETE,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged execution_complete for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def notify_execution_failed(
        self,
        intent_id: str,
        failed_task_id: str,
        error: str,
        rollback_succeeded: bool,
        requires_manual_intervention: list[str],
    ) -> str:
        message = {
            "result": "failure",
            "intent_status": "failed",
            "failed_task_id": failed_task_id,
            "error": error,
            "rollback_succeeded": rollback_succeeded,
            "requires_manual_intervention": requires_manual_intervention,
            "message": _build_failure_message(
                failed_task_id, rollback_succeeded, requires_manual_intervention
            ),
        }
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": EXECUTION_FAILED,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged execution_failed for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def notify_termination(
        self,
        intent_id: str,
        reason: str,
        *,
        phase: str = "tool_mapping",
        unmappable_tasks: list[dict] | None = None,
    ) -> str:
        message: dict[str, object] = {
            "result": "terminated",
            "intent_status": "terminated",
            "reason": reason,
            "phase": phase,
            "message": reason,
        }
        if unmappable_tasks:
            message["unmappable_tasks"] = unmappable_tasks
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": WORKFLOW_TERMINATION,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged workflow_termination for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def present_deletion_plan(self, intent_id: str, rollback_queue: list[dict]) -> str:
        enriched_queue = _enrich_queue_items(rollback_queue)
        irreversible_tasks = [t for t in enriched_queue if not t.get("rollback_tool_id")]
        message: dict = {
            "rollback_queue": enriched_queue,
            "task_count": len(rollback_queue),
            "irreversible_tasks": irreversible_tasks,
            "instructions": (
                "The following tasks will be executed to remove this intent. "
                "These are the rollback operations for each task that was originally deployed. "
                "Approve to proceed with deletion or cancel to keep the intent active."
            ),
        }
        if irreversible_tasks:
            message["irreversible_warning"] = (
                f"{len(irreversible_tasks)} task(s) cannot be undone: "
                + ", ".join(t["tool_id"] for t in irreversible_tasks)
            )
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": DELETION_APPROVAL,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged deletion_approval for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def record_deletion_response(self, interaction_id: str, approved: bool) -> None:
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "update_response",
            {
                "interaction_id": interaction_id,
                "user_response": json.dumps({"approved": approved}),
            },
        )
        logger.debug("Recorded deletion_response for interaction %s", interaction_id)

    def notify_deletion_complete(self, intent_id: str) -> str:
        message = {
            "result": "success",
            "intent_status": "deleted",
            "message": "Intent and all associated access control rules have been removed.",
        }
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": DELETION_COMPLETE,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged deletion_complete for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def notify_deletion_failed(
        self,
        intent_id: str,
        failed_task_id: str,
        error: str,
        requires_manual_intervention: list[str],
    ) -> str:
        message = {
            "result": "failure",
            "intent_status": "failed",
            "failed_task_id": failed_task_id,
            "error": error,
            "requires_manual_intervention": requires_manual_intervention,
            "message": (
                f"Deletion failed at task '{failed_task_id}'. "
                "The system has been left in a partially modified state. "
                "Manual intervention is required to restore consistency for task(s): "
                + ", ".join(requires_manual_intervention)
            ),
        }
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": DELETION_FAILED,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged deletion_failed for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def present_rollback_plan(
        self, intent_id: str, rollback_queue: list[dict], *, error: str
    ) -> str:
        enriched_queue = _enrich_queue_items(rollback_queue)
        irreversible_tasks = [
            t for t in enriched_queue if not t.get("rollback_tool_id")
        ]
        message: dict = {
            "rollback_queue": enriched_queue,
            "task_count": len(rollback_queue),
            "irreversible_tasks": irreversible_tasks,
            "error": error,
            "instructions": (
                "Task execution failed. The following rollback operations will revert "
                "previously executed tasks. Approve to proceed or cancel to handle manually."
            ),
        }
        if irreversible_tasks:
            message["irreversible_warning"] = (
                f"{len(irreversible_tasks)} task(s) cannot be undone: "
                + ", ".join(t["tool_id"] for t in irreversible_tasks)
            )
        message_json = json.dumps(message)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": ROLLBACK_APPROVAL,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged rollback_approval for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def record_rollback_response(self, interaction_id: str, approved: bool) -> None:
        self.logger.process_request(
            "user_interaction",
            "interaction",
            "update_response",
            {
                "interaction_id": interaction_id,
                "user_response": json.dumps({"approved": approved}),
            },
        )
        logger.debug("Recorded rollback_response for interaction %s", interaction_id)

    def initiate_deletion(self, intent_id: str) -> str:
        message_json = json.dumps(
            {"intent_id": intent_id, "action": "delete_requested"}
        )
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": DELETION_INITIATED,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged deletion_initiated for intent %s interaction %s",
            intent_id,
            interaction_id,
        )
        return interaction_id

    def send_notification(
        self, intent_id: str, message: str, level: str = "info"
    ) -> str:
        payload = {"message": message, "level": level}
        message_json = json.dumps(payload)
        interaction_id = self.logger.process_request(
            "user_interaction",
            "interaction",
            "store",
            {
                "intent_id": intent_id,
                "interaction_type": NOTIFICATION,
                "message": message_json,
            },
        )
        logger.debug(
            "Logged notification for intent %s interaction %s", intent_id, interaction_id
        )
        return interaction_id


_module: UserInteractionModule | None = None


def get_user_interaction() -> UserInteractionModule:
    global _module
    if _module is None:
        from modules.logger_retriever import get_logger_retriever

        _module = UserInteractionModule(logger_retriever=get_logger_retriever())
    return _module
