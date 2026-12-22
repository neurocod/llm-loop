"""The worktree pool's fixtures, registered here once for every test module:
each module that imported `pool_template` itself built a template of its own."""

from pool_support import pool_template, repos  # noqa: F401 -- fixtures
