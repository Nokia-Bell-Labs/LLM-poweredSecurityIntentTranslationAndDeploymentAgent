# Test sandbox fixtures

These files support filesystem ACL and permission tests. Some objects use
restricted ownership and modes that reflect real deployment scenarios.

After cloning the repository, recreate the baseline fixture with:

```bash
sudo IBSS_ROOT=/path/to/ibss python3 scripts/setup_test_environment.py
```

The setup script is the source of truth for fixture users, groups, ownership,
permissions, and contents.
