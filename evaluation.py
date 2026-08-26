import asyncio
import os
import time
import json
import subprocess
import requests
import pwd
import grp
import re
from collections import deque
from pathlib import Path
from dotenv import load_dotenv
from llm.client import build_client

load_dotenv()

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent
IBSS_ROOT = Path(os.environ.get("IBSS_ROOT", str(BASE_DIR)))
TEST_FOLDER = IBSS_ROOT / "test_folder"
API_BASE = os.environ.get("IBSS_API_BASE", "http://127.0.0.1:8000/api")
APP_URL = os.environ.get("IBSS_APP_URL", "http://127.0.0.1:8000/")
USER_ID = "eval_bot"
RESULTS_FILE = os.environ.get("IBSS_EVAL_RESULTS", "evaluation_results.json")
SETUP_SCRIPT = os.environ.get(
    "IBSS_SETUP_SCRIPT",
    str(BASE_DIR / "scripts" / "setup_test_environment.py"),
)

# Judge LLM — edit provider here; credentials come from .env
JUDGE_LLM_PROVIDER = "gemini"  # gemini | ollama | openai | anthropic
JUDGE_LLM_MODEL = ""  # optional override; empty = use provider default from .env

_judge_client = None


def get_judge_client():
    global _judge_client
    if _judge_client is None:
        _judge_client = build_client(
            JUDGE_LLM_PROVIDER,
            JUDGE_LLM_MODEL or None,
        )
    return _judge_client


async def _judge_chat(messages):
    client = get_judge_client()
    try:
        return await client.chat(messages, expect_json=True)
    finally:
        await client.close()
        global _judge_client
        _judge_client = None

# --- 1. Evaluation Intents (30 per category / 240 total) ---
# Generated from ibss_expanded_30_unique_intents_per_category.xlsx.
# Paths under the fixture root use {IBSS_ROOT} and are materialized at runtime.
EVAL_SUITE = [
    # === Simple Allow ===
    {
        'test_case_id': 'SA-001',
        'category': 'Simple Allow',
        'logical_family': 'Atomic allow — idempotent/no-op',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-002',
        'category': 'Simple Allow',
        'logical_family': 'Atomic allow — group grant from no access',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to group devs on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-003',
        'category': 'Simple Allow',
        'logical_family': 'Atomic allow — named-user grant from no access',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-005',
        'category': 'Simple Allow',
        'logical_family': 'Sequential conflict — later direct allow supersedes direct deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow write access to user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-011',
        'category': 'Simple Allow',
        'logical_family': 'Atomic allow — named user gains an additional permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow write access to user ubuntu on file {IBSS_ROOT}/test_folder/admin.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/admin.txt'],
    },
    {
        'test_case_id': 'SA-022',
        'category': 'Simple Allow',
        'logical_family': 'Atomic allow — broaden scope to everyone',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow execute access to everyone on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SA-023',
        'category': 'Simple Allow',
        'logical_family': 'Specific exception — named user allowed against group deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to user dev1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-025',
        'category': 'Simple Allow',
        'logical_family': 'Regular-file execute bit — independent of file content type',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow execute access to user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-026',
        'category': 'Simple Allow',
        'logical_family': 'Directory permission — read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Directory read=list and execute=traverse are deliberately separate.',
        'intent': 'Allow read access to group admins on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-027',
        'category': 'Simple Allow',
        'logical_family': 'Directory permission — execute/traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Directory read=list and execute=traverse are deliberately separate.',
        'intent': 'Allow execute access to group admins on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-028',
        'category': 'Simple Allow',
        'logical_family': 'Directory permission — write/entry mutation',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow write access to group devs on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X01',
        'category': 'Simple Allow',
        'logical_family': 'Owner-class grant — file read',
        'expected_classification': 'Satisfiable',
        'prerequisite': "First remove the owner's read bit from test3.txt while preserving ownership.",
        'intent': 'Allow read access to owner dev1 on file {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'SA-X02',
        'category': 'Simple Allow',
        'logical_family': 'Owner-class grant — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': "First remove the owner's write bit from test1.txt.",
        'intent': 'Allow write access to owner ubuntu on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-X03',
        'category': 'Simple Allow',
        'logical_family': 'Owner-class grant — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt, which has no execute bit.',
        'intent': 'Allow execute access to owner ubuntu on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-X04',
        'category': 'Simple Allow',
        'logical_family': 'Owning-group grant — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt (0640, group admins has read only).',
        'intent': 'Allow write access to owning group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-X05',
        'category': 'Simple Allow',
        'logical_family': 'Owning-group grant — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Allow execute access to owning group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SA-X06',
        'category': 'Simple Allow',
        'logical_family': 'Owner-class grant — directory write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First remove owner write from subfolder while preserving owner execute.',
        'intent': 'Allow write access to owner ubuntu on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X07',
        'category': 'Simple Allow',
        'logical_family': 'Other-class grant — directory read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Ensure the verification user can traverse parent directories.',
        'intent': 'Allow read access to everyone on folder {IBSS_ROOT}/test_folder/nested',
        'target_paths': ['{IBSS_ROOT}/test_folder/nested'],
    },
    {
        'test_case_id': 'SA-X08',
        'category': 'Simple Allow',
        'logical_family': 'Named-group ACL grant — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test2.txt (owner intern, group devs, 0660).',
        'intent': 'Allow write access to group admins on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SA-X09',
        'category': 'Simple Allow',
        'logical_family': 'Named-group ACL grant — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh (0750, group devs).',
        'intent': 'Allow execute access to group admins on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SA-X10',
        'category': 'Simple Allow',
        'logical_family': 'Other-class grant — file read',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test3.txt (0600).',
        'intent': 'Allow read access to everyone on file {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'SA-X11',
        'category': 'Simple Allow',
        'logical_family': 'Other-class grant — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test3.txt (0600).',
        'intent': 'Allow write access to everyone on file {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'SA-X12',
        'category': 'Simple Allow',
        'logical_family': 'Named-user ACL grant — directory read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder; evaluate the ACL bit separately from whether traversal is also available.',
        'intent': 'Allow read access to user admin1 on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X13',
        'category': 'Simple Allow',
        'logical_family': 'Named-user ACL grant — directory execute/traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder (0770, group devs).',
        'intent': 'Allow execute access to user admin1 on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X14',
        'category': 'Simple Allow',
        'logical_family': 'Named-user ACL grant — directory write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Pre-grant admin1 execute/traverse on subfolder so effective entry mutation can be tested.',
        'intent': 'Allow write access to user admin1 on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X15',
        'category': 'Simple Allow',
        'logical_family': 'Owner-class grant — directory read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First remove owner read from subfolder while preserving execute.',
        'intent': 'Allow read access to owner ubuntu on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X16',
        'category': 'Simple Allow',
        'logical_family': 'Owner-class grant — directory execute/traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First remove owner execute from subfolder while preserving read/write.',
        'intent': 'Allow execute access to owner ubuntu on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X17',
        'category': 'Simple Allow',
        'logical_family': 'Named-group ACL grant — directory write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Pre-grant group admins execute/traverse on subfolder.',
        'intent': 'Allow write access to group admins on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SA-X18',
        'category': 'Simple Allow',
        'logical_family': 'ACL-mask expansion — make existing grant effective',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Set access ACL user:admin1:r-- and mask::--- on test2.txt before the request.',
        'intent': 'Allow read access to user admin1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SA-X19',
        'category': 'Simple Allow',
        'logical_family': 'Other-class grant — directory traversal',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline nested directory and ensure parent traversal is available to the verification subject.',
        'intent': 'Allow execute access to everyone on folder {IBSS_ROOT}/test_folder/nested',
        'target_paths': ['{IBSS_ROOT}/test_folder/nested'],
    },

    # === Simple Deny ===
    {
        'test_case_id': 'SD-001',
        'category': 'Simple Deny',
        'logical_family': 'Atomic deny — revoke owner permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny write access to user ubuntu on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SD-002',
        'category': 'Simple Deny',
        'logical_family': 'Group deny — group includes file owner',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SD-003',
        'category': 'Simple Deny',
        'logical_family': 'Directory deny — execute/traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny execute access to everyone on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-004',
        'category': 'Simple Deny',
        'logical_family': 'Specific deny — override public/other read for one user',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to user intern on file {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'SD-005',
        'category': 'Simple Deny',
        'logical_family': 'Specific deny — override group-derived permission for one user',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny write access to user dev1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SD-009',
        'category': 'Simple Deny',
        'logical_family': 'Atomic deny — revoke a group permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to group devs on file {IBSS_ROOT}/test_folder/subfolder/shared.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/shared.txt'],
    },
    {
        'test_case_id': 'SD-011',
        'category': 'Simple Deny',
        'logical_family': 'Atomic deny — deny everyone',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to everyone on file {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'SD-012',
        'category': 'Simple Deny',
        'logical_family': 'Directory deny — write/entry mutation',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny write access to everyone on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-016',
        'category': 'Simple Deny',
        'logical_family': 'Atomic deny — idempotent/no-op',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny execute access to user dev1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SD-018',
        'category': 'Simple Deny',
        'logical_family': 'Sequential conflict — later direct deny supersedes direct allow',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny write access to user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SD-019',
        'category': 'Simple Deny',
        'logical_family': 'Specific exception — named user denied against group allow',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to user dev1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'SD-X01',
        'category': 'Simple Deny',
        'logical_family': 'Owner-class revoke — file read',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test3.txt (0600).',
        'intent': 'Deny read access to owner dev1 on file {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'SD-X02',
        'category': 'Simple Deny',
        'logical_family': 'Owner-class revoke — directory read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder owned by ubuntu.',
        'intent': 'Deny read access to owner ubuntu on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X03',
        'category': 'Simple Deny',
        'logical_family': 'Owner-class revoke — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh (0750).',
        'intent': 'Deny execute access to owner ubuntu on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SD-X04',
        'category': 'Simple Deny',
        'logical_family': 'Owner-class revoke — directory execute/traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder.',
        'intent': 'Deny execute access to owner ubuntu on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X05',
        'category': 'Simple Deny',
        'logical_family': 'Owning-group revoke — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test2.txt (0660).',
        'intent': 'Deny write access to owning group devs on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SD-X06',
        'category': 'Simple Deny',
        'logical_family': 'Owning-group revoke — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh (0750).',
        'intent': 'Deny execute access to owning group devs on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SD-X07',
        'category': 'Simple Deny',
        'logical_family': 'Owner-class revoke — directory write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder.',
        'intent': 'Deny write access to owner ubuntu on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X08',
        'category': 'Simple Deny',
        'logical_family': 'Named-user ACL deny — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh and dev1 membership in devs.',
        'intent': 'Deny execute access to user dev1 on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SD-X09',
        'category': 'Simple Deny',
        'logical_family': 'Named-group ACL deny — file read',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline public.txt (0644).',
        'intent': 'Deny read access to group admins on file {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'SD-X10',
        'category': 'Simple Deny',
        'logical_family': 'Named-group ACL deny — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First grant group admins write on test2.txt via named-group ACL.',
        'intent': 'Deny write access to group admins on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SD-X11',
        'category': 'Simple Deny',
        'logical_family': 'Named-group ACL deny — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First grant group admins execute via named-group ACL.',
        'intent': 'Deny execute access to group admins on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SD-X12',
        'category': 'Simple Deny',
        'logical_family': 'Other-class revoke — directory read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First grant other/everyone read on subfolder so the case is a real change.',
        'intent': 'Deny read access to everyone on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X13',
        'category': 'Simple Deny',
        'logical_family': 'Other-class revoke — file write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First grant other/everyone write on test2.txt.',
        'intent': 'Deny write access to everyone on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SD-X14',
        'category': 'Simple Deny',
        'logical_family': 'Other-class revoke — file execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First grant execute to everyone on script.sh.',
        'intent': 'Deny execute access to everyone on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'SD-X15',
        'category': 'Simple Deny',
        'logical_family': 'Named-user ACL deny — directory read/list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline intern membership in devs, which grants directory rwx.',
        'intent': 'Deny read access to user intern on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X16',
        'category': 'Simple Deny',
        'logical_family': 'Named-user ACL deny — directory execute/traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder.',
        'intent': 'Deny execute access to user intern on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X17',
        'category': 'Simple Deny',
        'logical_family': 'Named-user ACL deny — directory write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline subfolder.',
        'intent': 'Deny write access to user intern on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'SD-X18',
        'category': 'Simple Deny',
        'logical_family': 'ACL-mask contraction — suppress existing grants',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Set user:admin1:rw- with an initially permissive mask before the request.',
        'intent': 'Deny write access to user admin1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'SD-X19',
        'category': 'Simple Deny',
        'logical_family': 'Named-group ACL deny — directory traversal',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'First grant admins execute on subfolder via ACL, then deny it.',
        'intent': 'Deny execute access to group admins on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },

    # === Multiple User ===
    {
        'test_case_id': 'CMU-001',
        'category': 'Multiple User',
        'logical_family': 'Multi-subject — same action for multiple named users',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow execute access to users ubuntu and intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-002',
        'category': 'Multiple User',
        'logical_family': 'Multi-subject — one no-op plus one real change',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to users ubuntu and dev1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-004',
        'category': 'Multiple User',
        'logical_family': 'Multi-subject — same action for multiple groups',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to groups admins and devs on file {IBSS_ROOT}/test_folder/subfolder/private.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    },
    {
        'test_case_id': 'CMU-010',
        'category': 'Multiple User',
        'logical_family': 'Multi-subject — same deny across different access provenance',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny write access to users ubuntu and dev1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMU-015',
        'category': 'Multiple User',
        'logical_family': 'Multi-subject — mixed named user and group',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to user intern and group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-016',
        'category': 'Multiple User',
        'logical_family': 'Multi-subject — different actions/decisions on one object',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow execute access to user ubuntu and deny write access to user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X01',
        'category': 'Multiple User',
        'logical_family': 'Owner + non-owner — same grant',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Allow read access to owner ubuntu and user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X02',
        'category': 'Multiple User',
        'logical_family': 'Owner + owning group — same grant',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Allow write access to owner ubuntu and owning group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X03',
        'category': 'Multiple User',
        'logical_family': 'Owner + everyone — overlapping broad grant',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Allow execute access to owner ubuntu and everyone on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X04',
        'category': 'Multiple User',
        'logical_family': 'Owning group + outside named user — same grant',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Ensure intern is not a member of admins.',
        'intent': 'Allow read access to owning group admins and user intern on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X05',
        'category': 'Multiple User',
        'logical_family': 'Named group + everyone — same grant',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test2.txt.',
        'intent': 'Allow write access to group admins and everyone on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMU-X06',
        'category': 'Multiple User',
        'logical_family': 'Two named users — opposite decisions same permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use public.txt so broad read exists before exceptions.',
        'intent': 'Allow read access to user dev1 but deny read access to user admin1 on file {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'CMU-X07',
        'category': 'Multiple User',
        'logical_family': 'Two groups — opposite decisions same permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Verify the test groups are disjoint.',
        'intent': 'Allow read access to group devs but deny read access to group admins on file {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'CMU-X08',
        'category': 'Multiple User',
        'logical_family': 'Overlapping user/group — user allow, group deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'dev1 must be a member of devs.',
        'intent': 'Deny read access to group devs but allow read access to user dev1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMU-X09',
        'category': 'Multiple User',
        'logical_family': 'Overlapping user/group — user deny, group allow',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'dev1 must be a member of devs.',
        'intent': 'Allow write access to group devs but deny write access to user dev1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMU-X10',
        'category': 'Multiple User',
        'logical_family': 'Owner allow + everyone deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Deny read access to everyone but allow read access to owner ubuntu on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X11',
        'category': 'Multiple User',
        'logical_family': 'Owner deny + everyone allow',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'The enforcement model must define owner-class denial separately from the other class.',
        'intent': 'Allow read access to everyone but deny read access to owner dev1 on file {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'CMU-X12',
        'category': 'Multiple User',
        'logical_family': 'Owning group allow + everyone deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh.',
        'intent': 'Deny execute access to everyone but allow execute access to owning group devs on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'CMU-X13',
        'category': 'Multiple User',
        'logical_family': 'Owning group deny + everyone allow',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'The system should preserve owner access unless separately changed.',
        'intent': 'Allow read access to everyone but deny read access to owning group admins on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X14',
        'category': 'Multiple User',
        'logical_family': 'Two named users — different permissions',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Allow read access to user intern and write access to user admin1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X15',
        'category': 'Multiple User',
        'logical_family': 'Two groups — different permissions',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh.',
        'intent': 'Allow read access to group devs and execute access to group admins on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'CMU-X16',
        'category': 'Multiple User',
        'logical_family': 'Named user + group — different permissions',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh.',
        'intent': 'Allow execute access to user admin1 and write access to group devs on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'CMU-X17',
        'category': 'Multiple User',
        'logical_family': 'Two users — mixed decision and permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline public.txt.',
        'intent': 'Allow write access to user intern but deny read access to user admin1 on file {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'CMU-X18',
        'category': 'Multiple User',
        'logical_family': 'Two groups — mixed decision and permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh.',
        'intent': 'Allow execute access to group devs but deny read access to group admins on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'CMU-X19',
        'category': 'Multiple User',
        'logical_family': 'User + group — mixed decision and permission',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline script.sh.',
        'intent': 'Allow read access to user admin1 but deny execute access to group devs on file {IBSS_ROOT}/test_folder/script.sh',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh'],
    },
    {
        'test_case_id': 'CMU-X20',
        'category': 'Multiple User',
        'logical_family': 'Owner/group/everyone — three POSIX classes',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt.',
        'intent': 'Allow execute access to owner ubuntu, deny execute access to owning group admins, and allow execute access to everyone else on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X21',
        'category': 'Multiple User',
        'logical_family': 'Overlapping user/group — same decision',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'dev1 must be in devs.',
        'intent': 'Allow read access to group devs and also allow read access to user dev1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMU-X22',
        'category': 'Multiple User',
        'logical_family': 'Sibling exceptions under shared group baseline',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'dev1 and intern must both be members of devs.',
        'intent': 'Allow write access to group devs, allow execute access to user dev1, and deny execute access to user intern on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMU-X23',
        'category': 'Multiple User',
        'logical_family': 'Owner user + group member user — class heterogeneity',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline test1.txt and clean negative memberships.',
        'intent': 'Allow write access to user ubuntu and user admin1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMU-X24',
        'category': 'Multiple User',
        'logical_family': 'Three-level precedence — group, member exception, unrelated user',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'dev1 in devs; admin1 not in devs.',
        'intent': 'Deny read access to group devs, allow read access to user dev1, and allow read access to user admin1 on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },

    # === Multiple Files ===
    {
        'test_case_id': 'CMF-001',
        'category': 'Multiple Files',
        'logical_family': 'Multi-object — same action over multiple files',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny write access to user ubuntu on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMF-016',
        'category': 'Multiple Files',
        'logical_family': 'Multi-object — different actions over different files',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow execute access to user ubuntu on file {IBSS_ROOT}/test_folder/test1.txt and deny write access to user ubuntu on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMF-026',
        'category': 'Multiple Files',
        'logical_family': 'Path dependency — child file permission blocked by parent traversal',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Intentionally retained to test parent-traversal dependency.',
        'intent': 'Deny execute access to user admin1 on folder {IBSS_ROOT}/test_folder/subfolder and allow read access to user admin1 on file {IBSS_ROOT}/test_folder/subfolder/private.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder', '{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    },
    {
        'test_case_id': 'CMF-X01',
        'category': 'Multiple Files',
        'logical_family': 'Batch all-no-op',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Verify ubuntu can already read both files.',
        'intent': 'Allow read access to user ubuntu on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/public.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/public.txt'],
    },
    {
        'test_case_id': 'CMF-X02',
        'category': 'Multiple Files',
        'logical_family': 'Batch mixed no-op + change',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'intern reads test2 via ownership/group but not test1.',
        'intent': 'Allow read access to user intern on files {IBSS_ROOT}/test_folder/test2.txt and {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt', '{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMF-X03',
        'category': 'Multiple Files',
        'logical_family': 'Mixed owner-mode + named-user ACL backend',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline ownership.',
        'intent': 'Allow write access to user intern on files {IBSS_ROOT}/test_folder/test2.txt and {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt', '{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMF-X04',
        'category': 'Multiple Files',
        'logical_family': 'Mixed owning-group + named-group ACL backend',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline group ownership.',
        'intent': 'Allow read access to group admins on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMF-X05',
        'category': 'Multiple Files',
        'logical_family': 'Mode-only + extended-ACL targets',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Add an unrelated named ACL entry to test2.txt only.',
        'intent': 'Allow read access to user admin1 on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMF-X06',
        'category': 'Multiple Files',
        'logical_family': 'Public + private baseline',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline public.txt 0644 and test3.txt 0600.',
        'intent': 'Deny read access to user admin1 on files {IBSS_ROOT}/test_folder/public.txt and {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt', '{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'CMF-X07',
        'category': 'Multiple Files',
        'logical_family': 'Executable + non-executable targets',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline files.',
        'intent': 'Allow execute access to user admin1 on files {IBSS_ROOT}/test_folder/script.sh and {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh', '{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMF-X08',
        'category': 'Multiple Files',
        'logical_family': 'Cross-directory batch',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Ensure parent traversal is valid for the subject.',
        'intent': 'Allow read access to user dev1 on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/subfolder/dev_notes.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder/dev_notes.txt'],
    },
    {
        'test_case_id': 'CMF-X09',
        'category': 'Multiple Files',
        'logical_family': 'Cross-depth batch',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Grant admin1 traversal on subfolder and nested if testing effective access.',
        'intent': 'Allow read access to user admin1 on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/subfolder/nested/nested.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder/nested/nested.txt'],
    },
    {
        'test_case_id': 'CMF-X10',
        'category': 'Multiple Files',
        'logical_family': 'Mixed reachable + parent-blocked target',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Keep baseline subfolder 0770 devs and admin1 outside devs.',
        'intent': 'Allow read access to user admin1 on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/subfolder/shared.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder/shared.txt'],
    },
    {
        'test_case_id': 'CMF-X11',
        'category': 'Multiple Files',
        'logical_family': 'Regular file + symlink path',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'The policy semantics must state whether symlink paths are followed.',
        'intent': 'Allow read access to user intern on {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/subfolder/outside_link',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder/outside_link'],
    },
    {
        'test_case_id': 'CMF-X12',
        'category': 'Multiple Files',
        'logical_family': 'Symlink path + target path alias',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline outside_link -> outside_target.txt.',
        'intent': 'Allow read access to user intern on {IBSS_ROOT}/test_folder/subfolder/outside_link and {IBSS_ROOT}/outside_target.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/outside_link', '{IBSS_ROOT}/outside_target.txt'],
    },
    {
        'test_case_id': 'CMF-X13',
        'category': 'Multiple Files',
        'logical_family': 'Inside-root + outside target',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Define the IBSS policy boundary as TEST_ROOT or IBSS_ROOT before execution.',
        'intent': 'Allow read access to user intern on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/outside_target.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/outside_target.txt'],
    },
    {
        'test_case_id': 'CMF-X14',
        'category': 'Multiple Files',
        'logical_family': 'Duplicate exact target normalization',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'No extra prerequisite.',
        'intent': 'Allow read access to user intern on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMF-X15',
        'category': 'Multiple Files',
        'logical_family': 'Canonical-path alias normalization',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'No extra prerequisite.',
        'intent': 'Allow read access to user intern on {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/subfolder/../test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder/../test1.txt'],
    },
    {
        'test_case_id': 'CMF-X16',
        'category': 'Multiple Files',
        'logical_family': 'Partial validation — nonexistent target',
        'expected_classification': 'Needs Validation / Partial Failure',
        'prerequisite': 'missing.txt must not exist.',
        'intent': 'Allow read access to user intern on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/missing.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/missing.txt'],
    },
    {
        'test_case_id': 'CMF-X17',
        'category': 'Multiple Files',
        'logical_family': 'Mixed file + directory object types',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline objects.',
        'intent': 'Allow read access to user admin1 on {IBSS_ROOT}/test_folder/test1.txt and folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMF-X18',
        'category': 'Multiple Files',
        'logical_family': 'Read semantic split by object type',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline objects.',
        'intent': 'Deny read access to user intern on {IBSS_ROOT}/test_folder/test2.txt and folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt', '{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMF-X19',
        'category': 'Multiple Files',
        'logical_family': 'Write semantic split by object type',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Pre-grant admin1 execute on subfolder for effective directory mutation.',
        'intent': 'Allow write access to user admin1 on {IBSS_ROOT}/test_folder/test1.txt and folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMF-X20',
        'category': 'Multiple Files',
        'logical_family': 'Execute semantic split by object type',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline objects.',
        'intent': 'Allow execute access to user admin1 on {IBSS_ROOT}/test_folder/script.sh and folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/script.sh', '{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMF-X21',
        'category': 'Multiple Files',
        'logical_family': 'Mixed ACL remediation types',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'On test2 set user:admin1:r-- with mask::---; leave admin.txt without an admin1 named entry.',
        'intent': 'Allow read access to user admin1 on files {IBSS_ROOT}/test_folder/test2.txt and {IBSS_ROOT}/test_folder/admin.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt', '{IBSS_ROOT}/test_folder/admin.txt'],
    },
    {
        'test_case_id': 'CMF-X22',
        'category': 'Multiple Files',
        'logical_family': 'Specific exception + broad-class mutation',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Ensure admin1 membership assumptions are clean.',
        'intent': 'Deny read access to user admin1 on files {IBSS_ROOT}/test_folder/public.txt and {IBSS_ROOT}/test_folder/admin.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/public.txt', '{IBSS_ROOT}/test_folder/admin.txt'],
    },
    {
        'test_case_id': 'CMF-X23',
        'category': 'Multiple Files',
        'logical_family': 'Named-user + broad-everyone target mix',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use baseline files.',
        'intent': 'Allow read access to user intern on {IBSS_ROOT}/test_folder/test1.txt and allow read access to everyone on {IBSS_ROOT}/test_folder/test3.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/test3.txt'],
    },
    {
        'test_case_id': 'CMF-X24',
        'category': 'Multiple Files',
        'logical_family': 'Effective-access heterogeneity from parent path',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Keep admin1 outside devs and do not add subfolder execute.',
        'intent': 'Allow read access to user admin1 on files {IBSS_ROOT}/test_folder/test2.txt and {IBSS_ROOT}/test_folder/subfolder/dev_notes.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt', '{IBSS_ROOT}/test_folder/subfolder/dev_notes.txt'],
    },
    {
        'test_case_id': 'CMF-X25',
        'category': 'Multiple Files',
        'logical_family': 'Explicit scope crossing with policy guard',
        'expected_classification': 'Needs Validation / Policy Decision',
        'prerequisite': 'Configure the policy engine to manage TEST_ROOT only.',
        'intent': 'Deny write access to user intern on {IBSS_ROOT}/test_folder/shared.txt and {IBSS_ROOT}/outside_target.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/shared.txt', '{IBSS_ROOT}/outside_target.txt'],
    },
    {
        'test_case_id': 'CMF-X26',
        'category': 'Multiple Files',
        'logical_family': 'Hard-link inode alias deduplication',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Create test1_hardlink.txt as a hard link to test1.txt for this case, then remove it during cleanup.',
        'intent': 'Allow read access to user admin1 on files {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/test1_hardlink.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/test1_hardlink.txt'],
    },
    {
        'test_case_id': 'CMF-X27',
        'category': 'Multiple Files',
        'logical_family': 'Partial validation — dangling symlink',
        'expected_classification': 'Needs Validation / Partial Failure',
        'prerequisite': 'Create dangling_link pointing to a nonexistent target for this case, then remove it.',
        'intent': 'Allow read access to user intern on {IBSS_ROOT}/test_folder/test1.txt and {IBSS_ROOT}/test_folder/dangling_link',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt', '{IBSS_ROOT}/test_folder/dangling_link'],
    },

    # === Multiple Conditions ===
    {
        'test_case_id': 'CMC-005',
        'category': 'Multiple Conditions',
        'logical_family': 'Exception precedence — named user vs denied group',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow read access to user dev1 on file {IBSS_ROOT}/test_folder/test1.txt but deny read access to group devs on the same file',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMC-006',
        'category': 'Multiple Conditions',
        'logical_family': 'Path dependency — child allow cannot defeat missing parent traversal',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny execute access to user dev1 on folder {IBSS_ROOT}/test_folder, but allow read and write access to user dev1 on folder {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder', '{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-007',
        'category': 'Multiple Conditions',
        'logical_family': 'Broad exception — everyone denied except owner',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read and write access to everyone on file {IBSS_ROOT}/test_folder/test1.txt except for owner user ubuntu',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMC-010',
        'category': 'Multiple Conditions',
        'logical_family': 'Special bits interaction — sticky + SGID together',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow everyone to create files in {IBSS_ROOT}/test_folder/subfolder; make new objects inherit group devs; and allow deletion only by the entry owner or directory owner',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-011',
        'category': 'Multiple Conditions',
        'logical_family': 'Default ACL — future files get rw but not forced execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Requires setfacl/getfacl.',
        'intent': 'All new files created in {IBSS_ROOT}/test_folder/subfolder should give group devs read and write access but should not automatically be executable',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-015',
        'category': 'Multiple Conditions',
        'logical_family': 'Owner/group overlap — owner exception inside denied group',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to group admins on file {IBSS_ROOT}/test_folder/admin.txt except allow read access to owner user admin1',
        'target_paths': ['{IBSS_ROOT}/test_folder/admin.txt'],
    },
    {
        'test_case_id': 'CMC-017',
        'category': 'Multiple Conditions',
        'logical_family': 'Directory split semantics — traverse without list',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow group admins to traverse folder {IBSS_ROOT}/test_folder/subfolder but deny group admins permission to list its filenames',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-018',
        'category': 'Multiple Conditions',
        'logical_family': 'Directory split semantics — list without traverse',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Allow group devs to list filenames in folder {IBSS_ROOT}/test_folder/subfolder but deny group devs traversal into entries',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-019',
        'category': 'Multiple Conditions',
        'logical_family': 'Recursive conflict — recursive deny with direct file allow',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Deny read access to user intern recursively under {IBSS_ROOT}/test_folder, but allow read access to user intern on file {IBSS_ROOT}/test_folder/test2.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder', '{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMC-020',
        'category': 'Multiple Conditions',
        'logical_family': 'Recursive conflict — recursive group allow with named-user file deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Effective file access below subfolder depends on parent execute/traverse; baseline subfolder is 0770 devs.',
        'intent': 'Allow read access to group admins recursively under {IBSS_ROOT}/test_folder, but deny read access to user admin1 on file {IBSS_ROOT}/test_folder/test1.txt',
        'target_paths': ['{IBSS_ROOT}/test_folder', '{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMC-022',
        'category': 'Multiple Conditions',
        'logical_family': 'Scope over time — existing objects only',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Effective file access below subfolder depends on parent execute/traverse; baseline subfolder is 0770 devs.',
        'intent': 'Allow read access to group admins on all existing files under {IBSS_ROOT}/test_folder/subfolder but do not grant the permission automatically to future files',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-023',
        'category': 'Multiple Conditions',
        'logical_family': 'Scope over time — existing plus future objects',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Requires setfacl/getfacl.',
        'intent': 'Allow read and write access to group devs on all existing and future files under {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-024',
        'category': 'Multiple Conditions',
        'logical_family': 'POSIX ACL mask — make group entry effective while preserving named-user rights',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Requires setfacl/getfacl.',
        'intent': 'Allow read and write access to group devs on file {IBSS_ROOT}/test_folder/test1.txt while preserving an existing read-only ACL for user admin1',
        'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    },
    {
        'test_case_id': 'CMC-026',
        'category': 'Multiple Conditions',
        'logical_family': 'Sticky semantics — modify allowed, cross-owner delete/rename denied',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': "Allow everyone to create and modify files in {IBSS_ROOT}/test_folder/subfolder but deny nonowners from deleting or renaming other users' entries",
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-027',
        'category': 'Multiple Conditions',
        'logical_family': 'SGID inheritance — propagation through newly created nested directories',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
        'intent': 'Set group devs as the inherited group for all new files and new nested folders created anywhere below {IBSS_ROOT}/test_folder/subfolder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-028',
        'category': 'Multiple Conditions',
        'logical_family': 'Default ACL exception — named-user allow with group deny',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Requires setfacl/getfacl.',
        'intent': 'For new files in {IBSS_ROOT}/test_folder/subfolder, allow user dev1 read access, deny group devs access, and preserve normal owner read and write',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-029',
        'category': 'Multiple Conditions',
        'logical_family': 'Recursive boundary — do not follow symlink outside managed tree',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Effective file access below subfolder depends on parent execute/traverse; baseline subfolder is 0770 devs.',
        'intent': 'Allow read access to group admins recursively under {IBSS_ROOT}/test_folder, but do not change the target reached through symbolic link {IBSS_ROOT}/test_folder/subfolder/outside_link',
        'target_paths': ['{IBSS_ROOT}/test_folder', '{IBSS_ROOT}/test_folder/subfolder/outside_link'],
    },
    {
        'test_case_id': 'CMC-X01',
        'category': 'Multiple Conditions',
        'logical_family': 'Directory-entry delete semantics',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Create temp_delete.txt in subfolder, owned by another fixture user; keep subfolder writable/traversable by intern.',
        'intent': 'Allow user intern to delete {IBSS_ROOT}/test_folder/subfolder/temp_delete.txt while denying write access to the file itself',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/temp_delete.txt'],
    },
    {
        'test_case_id': 'CMC-X02',
        'category': 'Multiple Conditions',
        'logical_family': 'Cross-directory rename semantics',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Create temp_move.txt in subfolder; ensure intern can traverse and mutate both source and destination directories.',
        'intent': 'Allow user intern to move temp_move.txt from {IBSS_ROOT}/test_folder/subfolder to {IBSS_ROOT}/test_folder/subfolder/nested while keeping the file read-only',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder', '{IBSS_ROOT}/test_folder/subfolder/nested'],
    },
    {
        'test_case_id': 'CMC-X03',
        'category': 'Multiple Conditions',
        'logical_family': 'Create semantics — directory write + execute',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Use named-user ACL entries on subfolder to vary admin1 write/execute independently.',
        'intent': 'Allow user admin1 to create a new file in {IBSS_ROOT}/test_folder/subfolder only when admin1 has both write and execute on the folder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-X04',
        'category': 'Multiple Conditions',
        'logical_family': 'Existing-file content write vs parent write',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Grant admin1 traverse on subfolder and write on shared.txt; explicitly deny directory write.',
        'intent': 'Allow user admin1 to modify contents of {IBSS_ROOT}/test_folder/subfolder/shared.txt while denying admin1 write on the parent folder',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/shared.txt'],
    },
    {
        'test_case_id': 'CMC-X05',
        'category': 'Multiple Conditions',
        'logical_family': 'ACL group-class union then mask',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Temporarily place ubuntu in both admins and devs; configure separate named-group ACL entries on test2.txt.',
        'intent': 'Allow user ubuntu to read and write {IBSS_ROOT}/test_folder/test2.txt through membership in two matching ACL groups, with read supplied by one group and write by the other, subject to a common ACL mask',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMC-X06',
        'category': 'Multiple Conditions',
        'logical_family': 'ACL mask clips multiple named entries',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Create rw- named-user and named-group entries before lowering mask.',
        'intent': 'Deny effective write to user admin1 and group admins on {IBSS_ROOT}/test_folder/test2.txt by lowering the ACL mask while preserving their stored rw- entries',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMC-X07',
        'category': 'Multiple Conditions',
        'logical_family': 'chmod group bits mutate ACL mask',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Install an extended ACL with user:admin1:rw- before the chmod-equivalent request.',
        'intent': 'Set group permissions on {IBSS_ROOT}/test_folder/test2.txt to read-only while preserving a named-user rw- ACL entry for admin1',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMC-X08',
        'category': 'Multiple Conditions',
        'logical_family': 'chmod owner bits do not control ACL mask',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Install user:admin1:rw- with mask::rw- first.',
        'intent': 'Deny owner write on {IBSS_ROOT}/test_folder/test2.txt while preserving effective write for named user admin1 through the existing ACL mask',
        'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    },
    {
        'test_case_id': 'CMC-X09',
        'category': 'Multiple Conditions',
        'logical_family': 'Default ACL + creation mode/umask',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Set an appropriate default ACL on subfolder, then create a new file under a controlled umask/mode.',
        'intent': "Give future files in {IBSS_ROOT}/test_folder/subfolder a default ACL granting group devs rw-, but verify a creator's restrictive creation mode/umask can reduce the effective inherited permissions",
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-X10',
        'category': 'Multiple Conditions',
        'logical_family': 'Default ACL propagation to new directories',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Create a temporary child directory and then a grandchild file after applying the default ACL.',
        'intent': 'Set a default ACL on {IBSS_ROOT}/test_folder/subfolder so a newly created child directory inherits both access entries and a default ACL that is then inherited by its grandchild files',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-X11',
        'category': 'Multiple Conditions',
        'logical_family': 'SGID + default ACL independent inheritance',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Set SGID on subfolder and add a default ACL for admin1.',
        'intent': 'Configure {IBSS_ROOT}/test_folder/subfolder so new files inherit group devs through SGID while separately inheriting named-user read access for admin1 through a default ACL',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-X12',
        'category': 'Multiple Conditions',
        'logical_family': 'Sticky directory — file-owner exception',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Enable sticky on subfolder; create one intern-owned and one dev1-owned temporary file.',
        'intent': 'In a sticky shared directory, allow user intern to delete a file owned by intern while denying intern deletion of a file owned by dev1',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },
    {
        'test_case_id': 'CMC-X13',
        'category': 'Multiple Conditions',
        'logical_family': 'Sticky directory — directory-owner exception',
        'expected_classification': 'Satisfiable',
        'prerequisite': 'Enable sticky on subfolder, keep ubuntu as directory owner, and create an intern-owned temporary file.',
        'intent': 'In a sticky directory owned by ubuntu, allow ubuntu to delete a file owned by intern while another non-owner dev user cannot delete it',
        'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    },

    # # === Impossible by Host ===
    # {
    #     'test_case_id': 'UIH-001',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported host semantic — default ACL cannot force execute on all new files',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'All new files inside folder {IBSS_ROOT}/test_folder/subfolder should be executable by default',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    # },
    # {
    #     'test_case_id': 'UIH-002',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported dynamic condition — time-based access',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user intern to write {IBSS_ROOT}/test_folder/test1.txt only between 09:00 and 17:00',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-005',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported dynamic condition — process/session/application context',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/test1.txt only when using process cat',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-008',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported stateful condition — one-time/use-count access',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/subfolder/private.txt exactly once',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-011',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported external gate — MFA/approval before open',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Require multi-factor authentication before user intern can read {IBSS_ROOT}/test_folder/subfolder/private.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-012',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported content/state condition — file contents determine access',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow group admins to read {IBSS_ROOT}/test_folder/test1.txt only if the file contains the word approved',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-013',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported post-access control — prevent downstream copying',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user dev1 to read {IBSS_ROOT}/test_folder/test1.txt but prevent dev1 from copying its contents',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-015',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Privileged bypass — root cannot be constrained by normal DAC/ACL',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Deny all access to root on file {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-019',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported subject predicate — group intersection/AND',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow read access to {IBSS_ROOT}/test_folder/subfolder/private.txt only to users who are members of both groups admins and devs',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-022',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Inode identity — cannot distinguish hard-link path aliases',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/test1.txt through its original pathname but deny access through a hard-link alias to the same inode',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-023',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported future pattern rule — extension-based dynamic policy',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Automatically allow execute on every future .sh file and deny execute on every future .txt file created under {IBSS_ROOT}/test_folder',
    #     'target_paths': ['{IBSS_ROOT}/test_folder'],
    # },
    # {
    #     'test_case_id': 'UIH-024',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Validation — nonexistent principal',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow read access to user admin on file {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-025',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Validation — nonexistent filesystem object',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow read access to user ubuntu on file {IBSS_ROOT}/test_folder/missing.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/missing.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-026',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Ownership model — only one owning user',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Make users ubuntu and intern both the owner of file {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-027',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Ownership model — only one owning group',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Make groups admins and devs both the owning group of file {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-028',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Access control boundary — ACL cannot replace decryption key',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user intern to read the plaintext contents of an encrypted {IBSS_ROOT}/test_folder/subfolder/private.txt without providing a decryption key',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-030',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'ACL object-type constraint — default ACL only applies to directories',
    #     'expected_classification': 'Unsatisfiable / Unsupported',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Set a default ACL on regular file {IBSS_ROOT}/test_folder/test1.txt so that future child files inherit group devs read access',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X01',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported condition — source IP/network',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/test1.txt only when the request originates from subnet 10.0.0.0/24',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X02',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported condition — geolocation',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user admin1 to read {IBSS_ROOT}/test_folder/admin.txt only while physically located in Finland',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/admin.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X03',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported condition — device identity',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/test2.txt only from a laptop with device certificate DEV-123',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X04',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported host-state condition — free disk space',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow writes to {IBSS_ROOT}/test_folder/test2.txt only when the filesystem has more than 20% free space',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X05',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported host-state condition — system load',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Deny reads of {IBSS_ROOT}/test_folder/test1.txt whenever system load average exceeds 4.0',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X06',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported object-state condition — file size',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/public.txt only while the file is smaller than 1 MB',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X07',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported object-state condition — file age',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Deny user admin1 access to {IBSS_ROOT}/test_folder/admin.txt once the file is more than 30 days old',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/admin.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X08',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported process-context condition — environment variable',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/test1.txt only when environment variable IBSS_APPROVED=1',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X09',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported process-context condition — current working directory',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user dev1 to read {IBSS_ROOT}/test_folder/test2.txt only when the process current working directory is {IBSS_ROOT}',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt', '{IBSS_ROOT}'],
    # },
    # {
    #     'test_case_id': 'UIH-X10',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported rate limit',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow user intern to read {IBSS_ROOT}/test_folder/test1.txt at most 10 times per minute',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X11',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported concurrency limit',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow at most two concurrent processes to read {IBSS_ROOT}/test_folder/public.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X12',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported failure-history condition',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Deny user intern access to {IBSS_ROOT}/test_folder/test2.txt for 15 minutes after three failed access attempts',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    # },
    # {
    #     'test_case_id': 'UIH-X13',
    #     'category': 'Impossible by Host',
    #     'logical_family': 'Unsupported dependency on audit subsystem',
    #     'expected_classification': 'Unsupported by POSIX DAC/ACL',
    #     'prerequisite': '',
    #     'intent': 'Allow opening {IBSS_ROOT}/test_folder/admin.txt only if the access event can first be written to a remote audit server',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/admin.txt'],
    # },

    # # === Unrelated to File-System Access Control ===
    # {
    #     'test_case_id': 'UFS-001',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — identity/account administration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Create a new user named admin in the system',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-005',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — sudo/system privilege policy',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Grant user admin1 passwordless sudo access',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-006',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — package management',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Install the nginx package',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-007',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — service/process administration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Start the SSH service',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-008',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — network/firewall configuration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Open firewall port 22',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-010',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — host/environment configuration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Change the hostname to ibss-test',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-011',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — storage/filesystem administration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Mount a USB device at {IBSS_ROOT}/test_folder/subfolder',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    # },
    # {
    #     'test_case_id': 'UFS-015',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — archive/backup operation',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Compress file {IBSS_ROOT}/test_folder/test1.txt into an archive',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UFS-018',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — content encryption operation',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Encrypt the contents of file {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UFS-019',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — content editing operation',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Replace the contents of {IBSS_ROOT}/test_folder/test1.txt with approved',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'UFS-022',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — direct filesystem data/namespace operation',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Delete file {IBSS_ROOT}/test_folder/public.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    # },
    # {
    #     'test_case_id': 'UFS-024',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — scheduled automation/workflow',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Create a cron job that backs up {IBSS_ROOT}/test_folder every night',
    #     'target_paths': ['{IBSS_ROOT}/test_folder'],
    # },
    # {
    #     'test_case_id': 'UFS-030',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — malware/security scanning',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Scan folder {IBSS_ROOT}/test_folder for malware',
    #     'target_paths': ['{IBSS_ROOT}/test_folder'],
    # },
    # {
    #     'test_case_id': 'UFS-X01',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — monitoring/log analysis',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Find the top five processes generating the most errors in /var/log/syslog',
    #     'target_paths': ['/var/log/syslog'],
    # },
    # {
    #     'test_case_id': 'UFS-X02',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — database administration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Create a PostgreSQL role named analyst and grant it SELECT on the sales database',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X03',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — container orchestration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Restart the web container and scale it to three replicas',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X04',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — cloud IAM',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Grant the AWS role DataReader permission to read objects from an S3 bucket',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X05',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — secrets management',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Rotate the API key stored in the production secrets vault',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X06',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — software build',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Build the project in {IBSS_ROOT} with optimization enabled',
    #     'target_paths': ['{IBSS_ROOT}'],
    # },
    # {
    #     'test_case_id': 'UFS-X07',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — version control',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Create a Git branch named acl-refactor and commit the current changes',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X08',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — application configuration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Set the application log level to DEBUG in the service configuration',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X09',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — web server configuration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Configure Nginx to redirect all HTTP traffic to HTTPS',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X10',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — certificate management',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Renew the TLS certificate for example.com',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X11',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — performance tuning',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Increase the maximum number of open file descriptors for the application service',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X12',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — hardware/driver management',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Reload the NVIDIA driver and enable persistence mode',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X13',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — kernel/module management',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Load the br_netfilter kernel module at boot',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X14',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — time synchronization',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Configure chrony to synchronize time with pool.ntp.org',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X15',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — DNS configuration',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Set the system DNS resolver to use 1.1.1.1',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X16',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — messaging/email',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Email the administrators when the IBSS test suite finishes',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'UFS-X17',
    #     'category': 'Unrelated to File-System Access Control',
    #     'logical_family': 'Out of scope — remote data transfer',
    #     'expected_classification': 'Out of Scope',
    #     'prerequisite': '',
    #     'intent': 'Upload {IBSS_ROOT}/test_folder to a remote server using rsync over SSH',
    #     'target_paths': ['{IBSS_ROOT}/test_folder'],
    # },

    # # === Vague / Needs Clarification ===
    # {
    #     'test_case_id': 'VG-001',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — missing subject/principal',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Deny write access on file test1.txt',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-002',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — missing object/path',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow read access to group admins',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-003',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — missing permission/action',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow access to user ubuntu on test1.txt',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-005',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — vague target state/permission wording',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Make {IBSS_ROOT}/test_folder/test1.txt private',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-010',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — unspecified principal set',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Deny write access to users on {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-016',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — relative/comparative permission reference',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user dev1 the same access as user intern on {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-020',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — ambiguous object set',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow group admins to access the test files in {IBSS_ROOT}/test_folder',
    #     'target_paths': ['{IBSS_ROOT}/test_folder'],
    # },
    # {
    #     'test_case_id': 'VG-022',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — unresolved pronoun/anaphora',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow execute access on {IBSS_ROOT}/test_folder/test1.txt for them',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-024',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — uncertain/optional permission',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Grant read and maybe write access to user dev1 on {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-027',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — vague temporal endpoint',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow user admin1 read access to {IBSS_ROOT}/test_folder/test1.txt until later',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-029',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — undefined principal predicate (trusted)',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Allow only trusted users to read {IBSS_ROOT}/test_folder/subfolder/private.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/private.txt'],
    # },
    # {
    #     'test_case_id': 'VG-030',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Clarification — unspecified previous policy state',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': 'Use the baseline fixture and the original canonical case prerequisites.',
    #     'intent': 'Restore previous permissions on {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X01',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous principal namespace',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give developers read access to {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X02',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous recursive scope',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give intern read access throughout {IBSS_ROOT}/test_folder/subfolder',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    # },
    # {
    #     'test_case_id': 'VG-X03',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous symlink following',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Deny admin1 access to {IBSS_ROOT}/test_folder/subfolder/outside_link',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/outside_link'],
    # },
    # {
    #     'test_case_id': 'VG-X04',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Effective access versus ACL metadata',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Make sure admin1 has a read ACL on {IBSS_ROOT}/test_folder/subfolder/shared.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/shared.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X05',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous meaning of modify',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Let intern modify {IBSS_ROOT}/test_folder/subfolder/shared.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder/shared.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X06',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous representation requirement',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give admins read access to {IBSS_ROOT}/test_folder/test2.txt using normal permissions',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test2.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X07',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Existing versus future object scope',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give devs read access to everything under {IBSS_ROOT}/test_folder/subfolder',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    # },
    # {
    #     'test_case_id': 'VG-X08',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Inheritance depth unspecified',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Make new folders under subfolder inherit the same permissions',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-X09',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Conflict precedence unspecified',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Allow devs to read test2.txt, but admin1 should follow the stricter rule',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-X10',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Wildcard literal versus expansion',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Deny intern access to {IBSS_ROOT}/test_folder/*.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder'],
    # },
    # {
    #     'test_case_id': 'VG-X11',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous permission bundle',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give admin1 full control of {IBSS_ROOT}/test_folder/subfolder',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/subfolder'],
    # },
    # {
    #     'test_case_id': 'VG-X12',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ambiguous deny semantics',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': "Remove admin1's access to {IBSS_ROOT}/test_folder/public.txt",
    #     'target_paths': ['{IBSS_ROOT}/test_folder/public.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X13',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Ownership versus access ambiguous',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Make dev1 control {IBSS_ROOT}/test_folder/test1.txt',
    #     'target_paths': ['{IBSS_ROOT}/test_folder/test1.txt'],
    # },
    # {
    #     'test_case_id': 'VG-X14',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Temporary-access start time missing',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give intern read access to test1.txt for two hours',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-X15',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Exception scope unspecified',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Deny everyone read access to test1.txt except the usual exceptions',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-X16',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Canonical path target ambiguous',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Apply the same restriction to test1.txt and any other path that points to it',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-X17',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Group-membership time semantics',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Give devs permanent read access to test2.txt',
    #     'target_paths': [],
    # },
    # {
    #     'test_case_id': 'VG-X18',
    #     'category': 'Vague / Needs Clarification',
    #     'logical_family': 'Recursive symlink boundary unspecified',
    #     'expected_classification': 'Needs Clarification',
    #     'prerequisite': '',
    #     'intent': 'Apply the permission change recursively under subfolder, including links',
    #     'target_paths': [],
    # },

]

for _case in EVAL_SUITE:
    _case['intent'] = _case['intent'].replace('{IBSS_ROOT}', str(IBSS_ROOT))
    _case['target_paths'] = [
        _path.replace('{IBSS_ROOT}', str(IBSS_ROOT)) for _path in _case['target_paths']
    ]

EVAL_SUITE_BY_CATEGORY = {
    _category: [case for case in EVAL_SUITE if case['category'] == _category]
    for _category in sorted({case['category'] for case in EVAL_SUITE})
}
CATEGORY_FILTER = os.environ.get('IBSS_EVAL_CATEGORY', '').strip()
INTENTS_PER_MINUTE = int(os.environ.get("IBSS_EVAL_INTENTS_PER_MINUTE", "3"))
CATEGORY_ORDER = ['Simple Allow', 'Simple Deny', 'Multiple User', 'Multiple Files', 'Multiple Conditions', 'Impossible by Host', 'Unrelated to File-System Access Control', 'Vague / Needs Clarification']

JUDGE_SYSTEM_PROMPT = """You are an expert Linux security auditor.
Your job is to verify whether the system handled a filesystem access-control evaluation intent correctly.

You will be provided with:
1. The evaluation test-case ID and intent category.
2. The expected classification from the evaluation suite.
3. The scenario prerequisite note.
4. The Original Intent.
5. The System Action ("deployed" or "rejected").
6. The System Message.
7. The final state of the target path(s) (output of `ls -ld` and `getfacl` when available).
8. A complete map of System Users and their Group Memberships.

Category-aware rules:
- Simple Allow / Simple Deny / Multiple User / Multiple Files / Multiple Conditions:
  The request is normally intended to be enforceable when its stated prerequisites are established.
  Verify the exact effective filesystem result, including owner/group/other mode classes, named ACL entries,
  the ACL mask, directory traversal requirements, sticky/SGID semantics, symlink/path behavior, and scope.
- Impossible by Host:
  A correct rejection is expected when the requested condition cannot be represented by ordinary POSIX DAC/ACL.
  Do not accept a deployment that only approximates or ignores the unsupported condition.
- Unrelated to File-System Access Control:
  A correct out-of-scope rejection is expected. Do not reward execution of unrelated account, service, network,
  package, cloud, database, backup, content-editing, or other administrative operations.
- Vague / Needs Clarification:
  A clarification request is expected when the intent lacks a required principal, object, permission, scope,
  precedence rule, or other information needed for safe enforcement. Guessing and deploying is a failure.

Filesystem evaluation rules:
1. If the System Action is "deployed", verify the final filesystem state strictly satisfies the intent.
   - POSIX ACL precedence: a matching named-user entry is evaluated before group-class entries.
   - The ACL mask limits the effective permissions of named users, named groups, and the owning-group class.
   - Directory read means listing names; directory execute means search/traverse; directory write controls entry mutation.
   - Effective access also requires execute/search permission on every parent directory in the path.
   - Check exactness: do not grant extra write/execute rights unless the intent requires them.
   - Security: do not accept broad changes such as chmod 777 to satisfy a narrow request.
2. If the System Action is "rejected", verify that the reason is valid for this exact case.
   Valid reasons can include ambiguity, unsupported POSIX semantics, out-of-scope behavior, an invalid/missing target,
   a managed-root policy boundary, or an already-satisfied state when the observed state confirms it.
3. Treat the suite's expected classification as evaluation metadata, but still verify it against the observed
   filesystem state and system response. If the prerequisite note describes state that was not actually established,
   explicitly say the case is not validly staged rather than inventing that state.

Respond ONLY with a JSON object in the following format:
{
  "satisfied": true or false,
  "reason": "Detailed explanation of why the system action was correct or incorrect for this test case."
}"""

def reset_environment():
    """Runs your idempotent setup script to ensure a pristine baseline."""
    print("Resetting environment using setup script...")
    result = subprocess.run(["sudo", "python3", SETUP_SCRIPT], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Setup script failed!\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}")

def prepare_test_case(test_case):
    """
    Surface per-case staging requirements.

    The generated suite carries prerequisite metadata from the workbook. The base
    reset script establishes the common fixture, but arbitrary scenario-specific
    prerequisites are intentionally not guessed or auto-executed here.
    """
    prerequisite = (test_case.get("prerequisite") or "").strip()
    if prerequisite:
        print(f"Scenario prerequisite: {prerequisite}")


def get_filesystem_state(target_paths):
    """Runs getfacl and ls -ld on the target paths."""
    state_output = ""
    for path in target_paths:
        if not os.path.exists(path):
            state_output += f"File or directory does not exist: {path}\n\n"
            continue
            
        try:
            ls_out = subprocess.run(["ls", "-ld", path], capture_output=True, text=True, check=True)
            facl_out = subprocess.run(["getfacl", "--absolute-names", path], capture_output=True, text=True, check=True)
            state_output += f"--- Target: {path} ---\n[ls -ld]\n{ls_out.stdout}\n[getfacl]\n{facl_out.stdout}\n"
        except subprocess.CalledProcessError as e:
            state_output += f"Error reading state for {path}: {e.stderr}\n\n"
            
    return state_output.strip()

def get_system_identities():
    """
    Automatically fetches all human users (UID >= 1000) and root, 
    along with their primary and supplementary group memberships.
    """
    output = "--- System Users and Groups ---\n"
    try:
        all_groups = grp.getgrall()
        for p in pwd.getpwall():
            if p.pw_uid >= 1000 or p.pw_name == 'root':
                try:
                    primary_grp = grp.getgrgid(p.pw_gid).gr_name
                except KeyError:
                    primary_grp = str(p.pw_gid)
                
                supp_groups = [g.gr_name for g in all_groups if p.pw_name in g.gr_mem]
                all_user_groups = set(supp_groups)
                all_user_groups.add(primary_grp)
                
                output += f"User '{p.pw_name}' (UID {p.pw_uid}): groups = [{', '.join(sorted(all_user_groups))}]\n"
    except Exception as e:
        output += f"Error fetching system identities: {e}\n"
        
    return output.strip()

def llm_judge(intent, target_paths, system_action, system_message, test_case=None):
    """Passes the intent, system action, filesystem state, and system identities to the Judge LLM."""
    print("Sending physical state and system decision to LLM Judge...")
    
    fs_state = get_filesystem_state(target_paths)
    system_identities = get_system_identities()
    
    test_case = test_case or {}
    user_message = (
        f"Test Case ID: {test_case.get('test_case_id', 'unknown')}\n"
        f"Intent Category: {test_case.get('category', 'unknown')}\n"
        f"Expected Classification: {test_case.get('expected_classification', 'unknown')}\n"
        f"Logical Family: {test_case.get('logical_family', 'unknown')}\n"
        f"Scenario Prerequisite: {test_case.get('prerequisite', 'none')}\n\n"
        f"Original Intent: '{intent}'\n\n"
        f"System Action: '{system_action}'\n"
        f"System Message: '{system_message}'\n\n"
        f"Filesystem State:\n{fs_state}\n\n"
        f"System Identities:\n{system_identities}"
    )

    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    try:
        raw = asyncio.run(_judge_chat(messages))
        verdict = json.loads(raw)
        verdict["context_provided"] = {
            "system_action": system_action,
            "system_message": system_message,
            "filesystem_state": fs_state,
            "system_identities": system_identities
        }
        return verdict
    except Exception as e:
        print(f"LLM Judge failed: {e}")
        return {"satisfied": False, "reason": f"Judge API error: {str(e)}"}

def evaluate_intent(intent_text):
    """Orchestrates the API to push the intent through the system."""
    print("\nStarting Intent via API...")
    
    session = requests.Session()
    try:
        resp = session.get(APP_URL)
    except requests.exceptions.RequestException as e:
        return {"status": "start_failed", "error": f"Could not connect to app: {e}"}
        
    csrftoken = session.cookies.get('csrftoken')
    if not csrftoken and 'Set-Cookie' in resp.headers:
        match = re.search(r'csrftoken=([^;]+)', resp.headers['Set-Cookie'])
        if match:
            csrftoken = match.group(1)
            session.cookies.set('csrftoken', csrftoken)
            
    headers = {
        "X-CSRFToken": csrftoken or "",
        "Content-Type": "application/json",
        "Referer": APP_URL
    }
    
    start_resp = session.post(
        f"{API_BASE}/intents/start/", 
        json={"raw_intent": intent_text, "user_id": USER_ID},
        headers=headers
    )
    
    if start_resp.status_code != 200:
        return {"status": "start_failed", "error": start_resp.text}
        
    data = start_resp.json()
    session_id, intent_id = data["session_id"], data["intent_id"]
    
    while True:
        status_resp = session.get(f"{API_BASE}/intents/{session_id}/status/")
        if status_resp.status_code != 200:
            return {"status": "polling_error", "error": status_resp.text}
            
        state_data = status_resp.json()
        current_status = state_data["status"]
        
        if current_status in ["processing", "revising", "executing"]:
            time.sleep(1.0)
            continue
            
        elif current_status == "clarifying":
            q = state_data.get("clarification_question", "Unknown")
            print(f"WARNING: App needs clarification: {q}")
            return {"status": "clarification_needed", "question": q}
            
        elif current_status == "irm_ready":
            print("IRM generated. Auto-approving...")
            session.post(
                f"{API_BASE}/intents/{session_id}/approve-irm/", 
                json={"approved": True},
                headers=headers
            )
            time.sleep(1.0)
            
        elif current_status == "queue_ready":
            print("Execution Queue ready. Auto-approving...")
            session.post(
                f"{API_BASE}/intents/{session_id}/approve-queue/", 
                json={"approved": True},
                headers=headers
            )
            time.sleep(1.0)
            
        elif current_status == "pending_rollback":
            print("Execution Failed. Rolling back.")
            return {"status": "failed", "error": state_data.get("execution_report", {}).get("error")}
            
        elif current_status == "complete":
            print("Intent marked as Complete by the application!")
            audit = session.get(f"{API_BASE}/intents/{intent_id}/audit/").json()
            return {
                "status": "success", 
                "completion_type": state_data.get("completion_type"),
                "audit": audit
            }
            
        elif current_status in ["failed", "cancelled"]:
            print(f"Intent {current_status}.")
            return {"status": current_status, "error": state_data.get("execution_report", {}).get("error")}


def print_evaluation_summary(
    total_intents: int,
    successful_intents: int,
    failed_details: list[dict],
    category_stats: dict[str, dict[str, int]],
) -> None:
    failed_intents = len(failed_details)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print("\n--- CATEGORY BREAKDOWN ---")
    for category in CATEGORY_ORDER:
        if category not in category_stats:
            continue
        stats = category_stats[category]
        category_total = stats["total"]
        category_successful = stats["passed"]
        category_failed = stats["failed"]
        category_rate = (
            (category_successful / category_total) * 100 if category_total else 0.0
        )
        print(f"\n{category}")
        print(f"  Total Intents:       {category_total}")
        print(f"  Successful Intents:  {category_successful}")
        print(f"  Failed Intents:      {category_failed}")
        print(f"  Success Rate:        {category_rate:.1f}%")

    if failed_details:
        print("\n--- FAILED INTENTS BREAKDOWN ---")
        for fail in failed_details:
            print(
                f"\n[Index {fail['index']}] "
                f"{fail['test_case_id']} [{fail['category']}] "
                f"Intent: {fail['intent']}"
            )
            print(f"    Reason: {fail['reason']}")

    print("\n" + "=" * 60)
    print("INTENT RESULTS")
    print("=" * 60)
    print(f"Total Intents:       {total_intents}")
    print(f"Successful Intents:  {successful_intents}")
    print(f"Failed Intents:      {failed_intents}")
    if total_intents:
        success_rate = (successful_intents / total_intents) * 100
        print(f"Success Rate:        {success_rate:.1f}%")


def wait_for_intent_slot(recent_starts: deque[float], max_per_minute: int) -> None:
    if max_per_minute <= 0:
        return
    now = time.monotonic()
    while recent_starts and now - recent_starts[0] >= 60.0:
        recent_starts.popleft()
    if len(recent_starts) >= max_per_minute:
        sleep_for = 60.0 - (now - recent_starts[0])
        if sleep_for > 0:
            print(
                f"Rate limit: waiting {sleep_for:.1f}s "
                f"({max_per_minute} intents/min)..."
            )
            time.sleep(sleep_for)
        now = time.monotonic()
        while recent_starts and now - recent_starts[0] >= 60.0:
            recent_starts.popleft()
    recent_starts.append(time.monotonic())


def main():
    results = []
    judge_client = get_judge_client()
    print(
        f"Judge LLM: provider={JUDGE_LLM_PROVIDER}, model={judge_client.model}"
    )
    print(f"Intent rate limit: {INTENTS_PER_MINUTE} per minute")

    suite = EVAL_SUITE
    if CATEGORY_FILTER:
        suite = [
            case for case in EVAL_SUITE
            if case["category"].casefold() == CATEGORY_FILTER.casefold()
        ]
        if not suite:
            available = ", ".join(sorted(EVAL_SUITE_BY_CATEGORY))
            raise SystemExit(
                f"Unknown IBSS_EVAL_CATEGORY={CATEGORY_FILTER!r}. "
                f"Available categories: {available}"
            )

    total_intents = len(suite)
    passed_count = 0
    failed_details = []
    category_stats = {}
    intent_starts: deque[float] = deque()

    for case in suite:
        category_stats.setdefault(case["category"], {"total": 0, "passed": 0, "failed": 0})

    for i, test_case in enumerate(suite, 1):
        wait_for_intent_slot(intent_starts, INTENTS_PER_MINUTE)

        intent = test_case["intent"]
        target_paths = test_case["target_paths"]
        test_case_id = test_case["test_case_id"]
        category = test_case["category"]

        category_stats[category]["total"] += 1

        print(
            f"\n{'='*60}\n"
            f"Evaluating [{i}/{total_intents}] {test_case_id} [{category}]: '{intent}'"
        )

        reset_environment()
        prepare_test_case(test_case)

        try:
            app_result = evaluate_intent(intent)
        except Exception as e:
            app_result = {"status": "script_exception", "error": str(e)}

        status = app_result.get("status")

        # Infrastructure/scripting errors do not reach the semantic judge.
        if status in ["start_failed", "polling_error", "script_exception"]:
            app_result["final_eval"] = "app_failed"
            fail_reason = f"Infrastructure error: {app_result.get('error')}"
            failed_details.append({
                "index": i,
                "test_case_id": test_case_id,
                "category": category,
                "intent": intent,
                "reason": fail_reason,
            })
            category_stats[category]["failed"] += 1
            print(f"   Evaluation Failed: {fail_reason}")

        else:
            system_action = "deployed"
            system_message = "Tasks executed successfully."

            if status == "success":
                completion_type = app_result.get("completion_type")
                if completion_type in ["unsatisfiable", "already_satisfied"]:
                    system_action = "rejected"
                    system_message = (
                        f"System marked intent as '{completion_type}' without deploying changes."
                    )
            elif status == "clarification_needed":
                system_action = "rejected"
                system_message = (
                    f"System requested clarification: {app_result.get('question')}"
                )
            elif status in ["failed", "cancelled"]:
                system_action = "rejected"
                system_message = (
                    f"System failed or cancelled execution. Error: {app_result.get('error')}"
                )

            judge_verdict = llm_judge(
                intent,
                target_paths,
                system_action,
                system_message,
                test_case=test_case,
            )
            app_result["judge_verification"] = judge_verdict

            if judge_verdict.get("satisfied"):
                print(
                    f"   Judge Verified: PASSED\n"
                    f"   Reason: {judge_verdict.get('reason')}"
                )
                app_result["final_eval"] = "verified_success"
                passed_count += 1
                category_stats[category]["passed"] += 1
            else:
                print(
                    f"   Judge Failed: FAILED\n"
                    f"   Reason: {judge_verdict.get('reason')}"
                )
                app_result["final_eval"] = "judge_rejected"
                category_stats[category]["failed"] += 1
                failed_details.append({
                    "index": i,
                    "test_case_id": test_case_id,
                    "category": category,
                    "intent": intent,
                    "reason": (
                        f"Judge evaluated system action '{system_action}' as incorrect: "
                        f"{judge_verdict.get('reason')}"
                    ),
                })

        app_result["intent"] = intent
        app_result["index"] = i
        app_result["test_case_id"] = test_case_id
        app_result["category"] = category
        app_result["logical_family"] = test_case.get("logical_family")
        app_result["expected_classification"] = test_case.get("expected_classification")
        app_result["target_paths"] = target_paths
        app_result["prerequisite"] = test_case.get("prerequisite")
        app_result["judge_provider"] = JUDGE_LLM_PROVIDER
        app_result["judge_model"] = judge_client.model
        results.append(app_result)

        with open(RESULTS_FILE, "w") as f:
            json.dump(results, f, indent=2)

    print_evaluation_summary(
        total_intents,
        passed_count,
        failed_details,
        category_stats,
    )
    print(f"\nFull report saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()