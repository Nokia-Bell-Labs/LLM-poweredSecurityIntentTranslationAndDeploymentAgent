"""LLM prompt builders for intent processing. All functions return chat message lists."""

from __future__ import annotations

import json
from typing import Any

from tools.tool_docs import build_tool_selection_guide


TOOL_SELECTION_GUIDE = build_tool_selection_guide()


SYSTEM_INTENT_ANALYST = f"""You are a filesystem security expert. You analyze natural-language security intents and
convert them into structured Linux filesystem access control operations.

You understand:
- POSIX file permissions via chmod (octal modes)
- File ownership via chown
- POSIX ACLs via setfacl and getfacl
- POSIX ACL evaluation priority: Named user ACLs (u:username:) override any group ACLs. A specific user access grant overrides a group denial.
- Linux user and group permissions along with their inheritance rules, both POSIX ACLs and chmod/chown
- Special Linux Permissions (Sticky Bit, SUID, SGID)

Rules:
- Always output valid JSON when instructed. Never add explanations, preambles, or markdown outside the JSON object.
- If the path, subject (user or group), or permission level is ambiguous or missing, ask for clarification.
- Never assume or infer missing WHO, WHAT, or WHERE — ask instead.
- DO NOT implicitly add execute (x) permissions to directories if the user only requested "read". You must only grant the exact permissions requested. If directory traversal (execute) is functionally required but wasn't explicitly asked for, use `clarification_question` to ask the user before assuming.
- WHERE must be an absolute path starting with / inside the allowed sandbox; bare filenames (e.g. test1.txt) are not valid paths. Wildcard glob patterns (e.g. /srv/data/*.txt) are supported when path metadata expands them into an explicit authorized file list — generate tasks only for files in that list, never for the pattern itself or unlisted matches.
- Only use tools that are explicitly listed in the AVAILABLE TOOLS section when provided.
- Do not invent tool names or argument names.
- Choose the tool that actually enforces the intent; explain why in reasoning fields when asked.
- The system's scope is strictly Linux filesystem access control (permissions, ownership, ACLs). Setting Special Linux Permissions (Sticky Bit, SUID, SGID) for inheritance or execution control IS strictly in scope. Tasks such as user management (e.g., adding or removing users from groups), user account creation, database management, network configuration, or service management are out of scope.- NEVER suggest user management operations (like adding or removing users from groups) as a workaround. Do not suggest out-of-scope actions.
- EXCLUSIVE ACCESS RULE: When an intent specifies exclusive permissions (e.g., "deny everyone except X" or "only X can have access" or "deny everyone other than X"), this implies a requirement to explicitly GRANT the permission to X. You must always explicitly grant the access to the excepted user(s) if they do not already have it, in addition to denying others.
"""


def _examples_block(similar_examples: list[dict]) -> str:
    if not similar_examples:
        return ""
    lines = "\n".join(f"- Intent: {ex['intent_nl']}" for ex in similar_examples)
    return f"Similar examples for reference:\n{lines}\n"


def _resolution_state_block(
    resolved_dimensions: dict[str, str | None] | None,
    missing_dimensions: list[str] | None,
) -> str:
    if not resolved_dimensions and not missing_dimensions:
        return ""
    lines = ["Current resolution state:"]
    if resolved_dimensions:
        for dim in ("who", "what", "where"):
            val = resolved_dimensions.get(dim)
            lines.append(f"- {dim}: {val if val else '(not yet resolved)'}")
    if missing_dimensions:
        lines.append(f"Still missing: {', '.join(missing_dimensions)}")
    lines.append("")
    return "\n".join(lines)


def build_clarification_prompt(
    intent: str,
    history: list[dict],
    *,
    resolved_dimensions: dict[str, str | None] | None = None,
    missing_dimensions: list[str] | None = None,
    path_metadata: str = "",
    user_metadata: str = "",
) -> list[dict]:
    state_block = _resolution_state_block(resolved_dimensions, missing_dimensions)
    metadata_block = f"\n{path_metadata}\n" if path_metadata.strip() else ""
    user_block = f"\n{user_metadata}\n" if user_metadata.strip() else ""

    user_content = f'''Evaluate whether this filesystem security intent is clear enough to implement:

Original Intent: "{intent}"

{state_block}{metadata_block}{user_block}For a filesystem access control intent to be actionable, it must specify:
- WHO: a specific user or group (or everyone / owner / group / others)
- WHAT: a specific permission level (read, write, execute, or combination)
- WHERE: a specific absolute filesystem path starting with / (bare filenames like test1.txt are NOT valid)

Clarification rules:
- CRITICAL: You MUST preserve any previously resolved dimensions from the 'Current resolution state'. Do NOT output null for a dimension that was already resolved.
- If the user provides a new path or subject in the conversation history that conflicts with the Original Intent, prioritize the conversation history.
- Read the full conversation history and map each user answer to the correct dimension(s).
- User answers may resolve one or multiple dimensions at once; update resolved_dimensions accordingly.
- clarification_question may ask for one or multiple still-missing dimensions.
- A partial answer does NOT clear the intent if other dimensions remain missing.
- NEVER assume or infer unset dimensions.
- **ALREADY SATISFIED CHECK**: Cross-reference the intent against the provided Path and User metadata. Determine if the requested access is fully satisfied, partially satisfied, or not satisfied.
  - If FULLY SATISFIED: Set `is_fully_satisfied` to true, provide the exact reason in `satisfaction_message`, set `is_clear` to true, and set `understood_intent` to null.
  - If PARTIALLY SATISFIED: Set `is_partially_satisfied` to true, provide the exact reason in `satisfaction_message`.
    - If the user has NOT yet been informed about this partial satisfaction in the conversation history, set `is_clear` to false and use `clarification_question` to explain EXACTLY what is already satisfied (and why) and ask if they want to proceed with the remaining unsatisfied requirements.
    - If the user HAS already confirmed they want to proceed with the remaining requirements, set `is_clear` to true, and update `understood_intent` to ONLY include the UNSATISFIED requirements (completely drop the satisfied ones).
  - If the user explicitly declines to proceed with any remaining requirements, set `is_fully_satisfied` to true, set `satisfaction_message` to "Cancelled by user.", set `is_clear` to true, and `understood_intent` to null.
- NEVER include already satisfied requirements in the final `understood_intent` when proceeding.
- **IMPOSSIBILITY & SCOPE CHECK** (evaluate BEFORE the ALREADY SATISFIED CHECK when they conflict): Detect if any part of the intent is technically impossible due to Linux constraints (e.g., Linux POSIX ACLs and umask do not allow a file to be created with an executable bit set by default; it is always masked by the creating process) or is out of scope (e.g., user management like adding/removing users from groups, creating users, modifying databases, network configuration). Wildcard patterns are IN SCOPE when path metadata lists expanded matches; if more than 20 files match, only the first 20 are authorized.
  - If COMPLETELY IMPOSSIBLE/OUT-OF-SCOPE: Set `is_fully_satisfied` to true, set `is_unsatisfiable` to true, set `is_clear` to true, set `understood_intent` to null, and explain why in `satisfaction_message` (use phrases like "out of scope" or "not possible on Linux").
  - If PARTIALLY IMPOSSIBLE: Treat this exactly like a partially satisfied intent. Set `is_partially_satisfied` to true and `is_unsatisfiable` to false. Use `satisfaction_message` to explain what is impossible/out-of-scope and why.
    - If the user has NOT yet been informed, set `is_clear` to false and use `clarification_question` to ask if they want to proceed with the remaining satisfiable requirements. DO NOT suggest out-of-scope workarounds (e.g., do NOT suggest adding/removing users from groups to solve conflicts).
  - If the user explicitly declines to proceed with any remaining requirements, set `is_fully_satisfied` to true, set `satisfaction_message` to "Cancelled by user.", set `is_clear` to true, and `understood_intent` to null.
- In Linux POSIX ACLs, a named user entry ALWAYS overrides a group entry. If an intent grants access to a specific user but denies access to a group they belong to, this is a perfectly VALID configuration. Do NOT mark this as conflicting or impossible. Do NOT suggest user management operations (like adding or removing users from groups)at any point in the conversation.
- SUID bit allows users to execute binaries with the privileges of the file owner, SGID forces files to run with the group owner's privileges or causes new files in a directory to inherit that directory's group, and the Sticky Bit ensures that only a file's owner or root can delete or rename files within a shared directory
- Removing or denying permissions (like write access) from a file's owner is a VALID and SATISFIABLE operation. Do NOT mark this as impossible or out of scope just because the owner has the technical ability to revert the change. 
- If the user requests to deny permissions to the file's owner, do NOT mark it as impossible. Instead, set `is_clear` to false and use `clarification_question` to warn the user that the owner can revert the change, and ask if they want to simply remove the permission bits OR change the file's ownership (chown) to strictly enforce the denial.
Respond with only this JSON object:
{{
  "is_clear": true or false,
  "is_fully_satisfied": true or false,
  "is_partially_satisfied": true or false,
  "is_unsatisfiable": true or false,
  "satisfaction_message": "Clear explanation of what is already satisfied, impossible, or out of scope, and why; or null",
  "missing_dimensions": ["who", "what", "where"],
  "resolved_dimensions": {{
    "who": "resolved subject or null",
    "what": "resolved permission change or null",
    "where": "resolved absolute path or null"
  }},
  "clarification_question": "your question here, or null if clear",
  "understood_intent": "your consolidated interpretation containing ONLY the unsatisfied actionable intent, or null if fully satisfied or unclear"
}}
'''

    messages = [{"role": "system", "content": SYSTEM_INTENT_ANALYST}]

    for msg in history:
        messages.append(dict(msg))

    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"] = (
            f"{messages[-1]['content']}\n\n"
            f"--- SYSTEM EVALUATION INSTRUCTIONS ---\n{user_content}"
        )
    else:
        messages.append({"role": "user", "content": user_content})

    return messages

def _satisfied_requirements_block(satisfied_requirements_summary: str) -> str:
    summary = satisfied_requirements_summary.strip()
    if not summary:
        return ""
    return (
        "\nALREADY SATISFIED — EXCLUDED FROM SCOPE. "
        "DO NOT generate tasks, tools, or IRM scope for these:\n"
        f"{summary}\n"
    )


def _planning_scope_block(planning_intent: str, satisfied_requirements_summary: str) -> str:
    if not satisfied_requirements_summary.strip():
        return ""
    return (
        "\nPLANNING SCOPE — implement ONLY these unsatisfied requirements:\n"
        f'"{planning_intent}"\n'
    )


def _revision_context_block(revised_intent: str, revision_feedback: str) -> str:
    lines: list[str] = []
    if revised_intent.strip():
        lines.append(f'- Revised intent: "{revised_intent.strip()}"')
    if revision_feedback.strip():
        lines.append(f'- User feedback: "{revision_feedback.strip()}"')
    if not lines:
        return ""
    return (
        "\nREVISION CONTEXT (apply when mapping tasks):\n"
        + "\n".join(lines)
        + "\n"
    )


def build_decomposition_prompt(
    intent: str,
    similar_examples: list[dict],
    *,
    satisfied_requirements_summary: str = "",
) -> list[dict]:
    examples_block = _examples_block(similar_examples)
    satisfied_block = _satisfied_requirements_block(satisfied_requirements_summary)
    planning_block = _planning_scope_block(intent, satisfied_requirements_summary)
    user_content = f'''Analyze whether this filesystem security intent needs to be decomposed into multiple independent sub-intents.

Intent: "{intent}"
{satisfied_block}{planning_block}
A decomposition is needed when the intent involves:
- Multiple unrelated filesystem paths
- Multiple unrelated users or groups requiring different operations
- Operations that are logically independent of each other

A decomposition is NOT needed when:
- The intent targets one path with one subject
- Multiple operations must happen together on the same resource

{examples_block}Respond with only this JSON object:
{{
  "needs_decomposition": true or false,
  "requires_user_input": false,
  "sub_intents": [
    {{"id": "si_1", "description": "full natural-language description of this sub-intent"}}
  ],
  "reasoning": "brief explanation of decomposition decision"
}}

Each sub_intents entry must be exactly an object with string fields "id" and "description" only.
The "description" is the full NL sub-intent used by the task planner (not a nested IRM JSON).
If needs_decomposition is false, sub_intents must contain exactly one entry with the planning scope intent as the description.
Do NOT include sub-intents for requirements that are already satisfied.
'''
    return [{"role": "system", "content": SYSTEM_INTENT_ANALYST}, {"role": "user", "content": user_content}]


def build_task_generation_prompt(
    sub_intent: str,
    tools_context: str,
    similar_examples: list[dict],
    *,
    path_metadata: str = "",
    user_metadata: str = "",
    sub_intent_id: str = "",
    satisfied_requirements_summary: str = "",
) -> list[dict]:
    examples_block = _examples_block(similar_examples)
    metadata_block = f"\n{path_metadata}\n" if path_metadata.strip() else ""
    user_block = f"\n{user_metadata}\n" if user_metadata.strip() else ""
    satisfied_block = _satisfied_requirements_block(satisfied_requirements_summary)
    planning_block = _planning_scope_block(sub_intent, satisfied_requirements_summary)
    id_hint = (
        f'\nUse task_id values prefixed with "{sub_intent_id}_" (e.g. "{sub_intent_id}_t_1").\n'
        if sub_intent_id
        else ""
    )
    user_content = f'''Generate the concrete filesystem tasks required to fulfill this security intent:

Intent: "{sub_intent}"
{satisfied_block}{planning_block}{metadata_block}{user_block}
{tools_context}

{TOOL_SELECTION_GUIDE}

{examples_block}Scope rules:
- Generate tasks ONLY for paths explicitly named in this sub-intent above.
- Do NOT invent operations on other paths from a parent or sibling intent.
- Do NOT generate tasks for permissions or access requirements that are ALREADY SATISFIED according to the Path and User metadata. If no tasks are needed, return an empty list `[]` for tasks.
- If the sub-intent is ambiguous or missing WHO/WHAT/WHERE, set requires_user_input to true and provide clarification_question.
- If the intent subject matches the file owner in path metadata, describe chmod (not setfacl) in the task description.
- For partial permission changes (e.g., removing just read access), DO NOT calculate or propose a new absolute octal mode (like 000 or 750) in your description. Simply describe the specific bits to grant or deny.
- Emit at most ONE chmod task per filesystem path. Combine multiple bit changes on the same path into a single task description.
{id_hint}
For each task:
- Describe what the task does on the filesystem
- Name the intended tool category in the description (e.g. "Use chmod to remove owner write on …")
- State whether the operation is reversible (true/false)
- If reversible, describe the rollback task (how to undo it)
- If not reversible, set rollback_description to null

Respond with only this JSON object:
{{
  "requires_user_input": false,
  "clarification_question": null,
  "tasks": [
    {{
      "task_id": "t_1",
      "description": "description of what this task does",
      "is_reversible": true or false,
      "rollback_description": "description of how to undo, or null"
    }}
  ],
  "reasoning": "brief explanation of why these tasks were chosen"
}}

Generate only the minimum tasks needed. Do not add redundant tasks.
'''
    return [{"role": "system", "content": SYSTEM_INTENT_ANALYST}, {"role": "user", "content": user_content}]


def build_tool_mapping_prompt(
    tasks: list[dict],
    tools_context: str,
    similar_examples: list[dict],
    *,
    path_metadata: str = "",
    user_metadata: str = "",
    satisfied_requirements_summary: str = "",
    planning_intent: str = "",
    revision_context: str = "",
) -> list[dict]:
    task_lines = []
    for t in tasks:
        task_lines.append(
            f"- task_id: {t.get('task_id')}\n"
            f"  description: {t.get('description')}\n"
            f"  is_reversible: {t.get('is_reversible')}\n"
            f"  rollback_description: {t.get('rollback_description')}"
        )
    tasks_block = "\n".join(task_lines)
    examples_block = _examples_block(similar_examples)
    metadata_block = f"\n{path_metadata}\n" if path_metadata.strip() else ""
    user_block = f"\n{user_metadata}\n" if user_metadata.strip() else ""
    satisfied_block = _satisfied_requirements_block(satisfied_requirements_summary)
    planning_block = _planning_scope_block(planning_intent, satisfied_requirements_summary)
    revision_block = revision_context
    user_content = f"""Map each of the following tasks to the correct filesystem tool and generate the exact arguments.

{tools_context}

{TOOL_SELECTION_GUIDE}
{satisfied_block}{planning_block}{revision_block}{metadata_block}{user_block}
Tasks to map:
{tasks_block}

{examples_block}Tool mapping rules:
- Map owner permission changes to chmod, NOT named-user setfacl (u:owner:).
- When path metadata shows subject == owner, map permission changes to chmod.
- Map owning-group permission changes to chmod who:group, NOT setfacl g:owninggroup:.
- Map ownership transfers to chown.
- Use setfacl only for per-user or per-group ACL on subjects where chmod owner/group/other bits are insufficient (typically non-owner subjects).
- Use setfacl mask (subject_type: mask) only when required — when named-entry changes alone cannot achieve the intent; do not add mask for owner or owning-group intents.
- For partial permission changes, MUST use permission_changes (chmod) or acl_changes (setfacl); only change the specified bits — do NOT calculate or guess a new octal mode or full ACL mask.
- Use absolute mode or acl_spec only when the intent replaces the entire permission set (e.g. "set permissions to 750").
- Arguments must match the argument specification for each tool exactly.
- For reversible tasks, provide rollback_tool_id and rollback_arguments.
- Rollback must restore filesystem state BEFORE the primary operation runs.
- Use path metadata pre-change values for rollback arguments — do not guess modes or ACLs.
- Only use tool_ids that appear in the AVAILABLE TOOLS section above.
- Do not invent tool names or argument names.
- Use chmod if possible instead of setfacl if the subject is the owner.
- If no suitable tool exists for a task, add it to unmappable_tasks.

Examples:
- Task: "deny write for owner ubuntu on /srv/data/file.txt" (path metadata shows mode=755)
  → tool_id: chmod, arguments: {{"path": "/srv/data/file.txt", "permission_changes": [{{"who": "owner", "permission": "write", "action": "deny"}}]}},
    rollback_tool_id: chmod, rollback_arguments: {{"path": "/srv/data/file.txt", "mode": "755"}}
- Task: "deny write for user bob on /srv/data/file.txt" (bob is not the owner)
  → tool_id: setfacl, arguments: {{"path": "/srv/data/file.txt", "acl_changes": [{{"subject_type": "user", "subject": "bob", "permission": "write", "action": "deny"}}]}}
- Task: "set permissions on /srv/data to 750"
  → tool_id: chmod, arguments: {{"path": "/srv/data", "mode": "750"}}
- Task: "change owner of /srv/data to alice"
  → tool_id: chown, arguments: {{"path": "/srv/data", "owner": "alice", "group": ""}}
- Task: "change group of /srv/data to devs"
  → tool_id: chown, arguments: {{"path": "/srv/data", "owner": "", "group": "devs"}}

Respond with only this JSON object:
{{
  "requires_user_input": false,
  "clarification_question": null,
  "tool_mappings": [
    {{
      "task_id": "t_1",
      "tool_id": "exact_tool_id_from_available_tools",
      "arguments": {{"arg_name": "arg_value"}},
      "rollback_tool_id": "exact_tool_id or null",
      "rollback_arguments": {{"arg_name": "arg_value"}} or null,
      "reasoning": "why this tool was chosen"
    }}
  ],
  "unmappable_tasks": [
    {{
      "task_id": "t_x",
      "reason": "why no tool could be found"
    }}
  ]
}}
"""
    return [{"role": "system", "content": SYSTEM_INTENT_ANALYST}, {"role": "user", "content": user_content}]


def build_irm_generation_prompt(
    intent: str,
    sub_intents: list[dict],
    task_mappings: list[dict],
    owner: str,
    *,
    decomposition_reasoning_id: str | None = None,
    tool_mapping_reasoning_id: str | None = None,
    pipeline_tasks: list[dict] | None = None,
    satisfied_requirements_summary: str = "",
    audit_raw_intent: str = "",
) -> list[dict]:
    sub_lines = "\n".join(
        f"- id: {si.get('id')}, description: {si.get('description')}" for si in sub_intents
    )
    map_lines = []
    for m in task_mappings:
        map_lines.append(
            f"- task_id: {m.get('task_id')}, tool: {m.get('tool_id')}, "
            f"arguments: {m.get('arguments')}, rollback_tool: {m.get('rollback_tool_id')}, "
            f"rollback_args: {m.get('rollback_arguments')}"
        )
    mappings_block = "\n".join(map_lines)
    task_reason_block = ""
    if pipeline_tasks:
        tr_lines = [
            f"- task_id: {t.get('task_id')}, task_plan_reasoning_id: {t.get('reasoning_id')!r}"
            for t in pipeline_tasks
            if t.get("task_id")
        ]
        if tr_lines:
            task_reason_block = (
                "\nTask planning audit IDs (set AssociatedTask.reasoning_id when task_id matches):\n"
                + "\n".join(tr_lines)
                + "\n"
            )
    reasoning_instructions = ""
    if decomposition_reasoning_id or tool_mapping_reasoning_id:
        parts = ["\nPersisted reasoning record IDs from earlier pipeline steps (copy these exact strings into reasoning_id fields where applicable):"]
        if decomposition_reasoning_id and len(sub_intents) != 1:
            parts.append(
                f'- decomposition_reasoning_id: "{decomposition_reasoning_id}" '
                "(use on each nested IRM object under sub_intents, not on the root.)"
            )
        if tool_mapping_reasoning_id:
            parts.append(
                f'- tool_mapping_reasoning_id: "{tool_mapping_reasoning_id}" '
                "(use on the root IRM; use on AssociatedTasks including rollback tasks when no task-specific id exists.)"
            )
        reasoning_instructions = "\n".join(parts) + "\n"
    flat_irm_note = ""
    if len(sub_intents) == 1:
        flat_irm_note = (
            "\nThere is exactly one sub-intent from decomposition. "
            "Produce a flat IRM: put all associated_tasks on the root and leave sub_intents empty.\n"
        )
    satisfied_block = _satisfied_requirements_block(satisfied_requirements_summary)
    planning_block = _planning_scope_block(intent, satisfied_requirements_summary)
    audit_note = ""
    if audit_raw_intent.strip() and audit_raw_intent.strip() != intent.strip():
        audit_note = (
            f'\nAudit note: metadata.raw_intent_in_NL will be set programmatically to the '
            f'original user request ("{audit_raw_intent}"). Do not plan tasks for already '
            f'satisfied parts of that original request.\n'
        )
    user_content = f'''Generate the complete Intent Representation Model (IRM) JSON for this filesystem security intent.

Planning intent (unsatisfied scope only): "{intent}"
Owner (user_id): "{owner}"
{satisfied_block}{planning_block}{audit_note}
Sub-intents from decomposition (each item is id + NL description only — not a full IRM):
{sub_lines}

Task and tool mappings:
{mappings_block}
{task_reason_block}
{reasoning_instructions}{flat_irm_note}
IRM schema to follow exactly for the root object:
{{
  "intent_id": "generate a uuid4 string",
  "intent_status": "provisioning",
  "action": "one of: allow, deny, create, delete, update",
  "scope": [{{"type": "path or user or group", "value": "the actual value"}}],
  "conditions": {{
    "combiner": "AND or OR or NOT",
    "rules": [
      {{"field": "arbitrary field", "operator": "operator string", "value": "arbitrary value"}},
      {{
        "combiner": "AND or OR or NOT",
        "rules": [
          {{"field": "field_name", "operator": "operator", "value": "value"}}
        ]
      }}
    ]
  }},
  "owner": "{owner}",
  "parent_id": null,
  "depends_on": [],
  "sub_intents": [],
  "metadata": {{
    "raw_intent_in_NL": "placeholder — set programmatically from audit text",
    "version": "1.0",
    "timestamp": "ISO 8601 timestamp"
  }},
  "associated_tasks": [
    {{
      "task_id": "use the task_id from the mappings above",
      "tool": "tool_id",
      "arguments": ["arg1_value", "arg2_value"],
      "task_status": "pending",
      "depends_on": [],
      "reasoning_id": null,
      "task_type": "primary",
      "rollback_tasks": ["rollback_task_id if applicable"]
    }}
  ],
  "reasoning_id": null
}}

If there are no conditions, set "conditions" to {{"combiner": "AND", "rules": []}}.
Do not omit the "conditions" key. Do not use a JSON array for conditions.

For each AssociatedTask, "arguments" may be either a JSON array of strings in tool invocation order, or the same JSON object shape as in tool_mappings (named keys such as path, mode, acl_spec, original_acl, etc.). Both forms are accepted.

The root "sub_intents" array (if non-empty) must contain full IRM-shaped objects: same keys and value types as the root
(intent_id, intent_status, action, scope, conditions, owner, parent_id, depends_on, sub_intents, metadata,
associated_tasks, reasoning_id). Each child matches the same schema as the root (recursive IRM tree).

Example of one minimal child IRM when you have exactly one logical sub-intent with its own tasks (adjust fields to match the real decomposition):
{{
  "intent_id": "generate a uuid4 string",
  "intent_status": "provisioning",
  "action": "allow",
  "scope": [{{"type": "path", "value": "/example/path"}}],
  "conditions": {{"combiner": "AND", "rules": []}},
  "owner": "{owner}",
  "parent_id": null,
  "depends_on": [],
  "sub_intents": [],
  "metadata": {{"raw_intent_in_NL": "NL for this sub-intent", "version": "1.0", "timestamp": "ISO 8601 timestamp"}},
  "associated_tasks": [],
  "reasoning_id": null
}}

For rollback tasks: create a separate AssociatedTask entry with task_type "rollback" for each rollback operation, and reference its task_id in the primary task's rollback_tasks list.

Respond with only the IRM JSON object. No markdown. No explanation. No wrapper key.
'''
    return [{"role": "system", "content": SYSTEM_INTENT_ANALYST}, {"role": "user", "content": user_content}]


def build_irm_revision_prompt(
    current_irm: dict[str, Any],
    feedback: str,
    *,
    planning_intent: str = "",
    satisfied_requirements_summary: str = "",
) -> list[dict]:
    extra = ""
    if satisfied_requirements_summary.strip():
        extra += (
            f"\nALREADY SATISFIED (do not re-introduce tasks for these):\n"
            f"{satisfied_requirements_summary.strip()}\n"
        )
    if planning_intent.strip():
        extra += (
            f"\nPLANNING SCOPE (revise only within this unsatisfied scope):\n"
            f"{planning_intent.strip()}\n"
        )
    extra += (
        "\nmetadata.raw_intent_in_NL is the original user request for audit — "
        "do not use it to add tasks for already-satisfied requirements.\n"
    )
    user_content = f"""Revise the following IRM based on the user's feedback.
{extra}
Current IRM:
{json.dumps(current_irm, indent=2)}

User feedback:
{feedback}

Apply the feedback to correct the IRM. Keep all fields that do not need changing.
The "conditions" field must be an object with "combiner" and "rules" (not an array). Empty conditions: {{"combiner": "AND", "rules": []}}.
If the IRM contains a non-empty "sub_intents" array, each element must be a full IRM object using the same schema and field types as the root (nested "sub_intents" allowed recursively).
Respond with only the corrected IRM JSON object. No markdown. No explanation.
"""
    return [{"role": "system", "content": SYSTEM_INTENT_ANALYST}, {"role": "user", "content": user_content}]
