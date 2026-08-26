"""Tests for helpers.intent.satisfaction."""

from helpers.intent.satisfaction import assess_satisfaction, infer_display_action, infer_display_scope


def test_assess_satisfaction_fully_satisfied_read_via_group():
    text = "grant read to alice on /srv/data/file.txt"
    path_records = [
        {
            "path": "/srv/data/file.txt",
            "exists": True,
            "owner": "root",
            "group": "devs",
            "mode": "640",
            "acl": "",
        }
    ]
    user_records = [{"username": "alice", "groups": ["devs"]}]
    result = assess_satisfaction(text, path_records, user_records)
    assert result.fully_satisfied is True
    assert result.partially_satisfied is False
    assert "already granted" in result.satisfied_summary.lower()


def test_assess_satisfaction_deny_read_not_satisfied_via_others():
    """Regression: mode 664 grants read via others; deny for non-group user is unsatisfied."""
    text = "Deny read access to user ubuntu on /home/ubuntu/ibss/test_folder/test1.txt"
    path_records = [
        {
            "path": "/home/ubuntu/ibss/test_folder/test1.txt",
            "exists": True,
            "owner": "admin1",
            "group": "admin1",
            "mode": "664",
            "acl": "",
        }
    ]
    user_records = [{"username": "ubuntu", "groups": ["ubuntu"]}]
    result = assess_satisfaction(text, path_records, user_records)
    assert result.fully_satisfied is False
    assert result.partially_satisfied is False
    assert "still needs to be denied" in result.unsatisfied_summary.lower()


def test_assess_satisfaction_grant_read_satisfied_via_others():
    text = "grant read to bob on /srv/data/file.txt"
    path_records = [
        {
            "path": "/srv/data/file.txt",
            "exists": True,
            "owner": "root",
            "group": "root",
            "mode": "644",
            "acl": "",
        }
    ]
    user_records = [{"username": "bob", "groups": ["users"]}]
    result = assess_satisfaction(text, path_records, user_records)
    assert result.fully_satisfied is True
    assert "already granted" in result.satisfied_summary.lower()


def test_assess_satisfaction_deny_read_not_satisfied_for_owner():
    text = "deny read to alice on /srv/data/file.txt"
    path_records = [
        {
            "path": "/srv/data/file.txt",
            "exists": True,
            "owner": "alice",
            "group": "devs",
            "mode": "640",
            "acl": "",
        }
    ]
    user_records = [{"username": "alice", "groups": ["users"]}]
    result = assess_satisfaction(text, path_records, user_records)
    assert result.fully_satisfied is False
    assert "still needs to be denied" in result.unsatisfied_summary.lower()


def test_infer_display_helpers():
    text = "deny write for bob on /srv/data"
    assert infer_display_action(text) == "deny"
    assert infer_display_scope(text) == [{"type": "path", "value": "/srv/data"}]


def test_assess_satisfaction_skips_wildcard_records():
    text = "deny write on /srv/*.txt"
    path_records = [
        {
            "path": "/srv/*.txt",
            "exists": True,
            "is_wildcard": True,
            "files_covered": ["/srv/a.txt"],
            "total_count": 1,
        }
    ]
    result = assess_satisfaction(text, path_records, [])
    assert result.fully_satisfied is False
    assert result.partially_satisfied is False
